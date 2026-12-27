use super::*;
use crate::test_fixture::{create_tiny_model_with_context, http_request};

struct Daemon {
    server: Arc<InferenceServer>,
    worker: Option<std::thread::JoinHandle<()>>,
    path: PathBuf,
}
impl Daemon {
    fn start(tag: &str, config: ServerConfig) -> Self {
        Self::start_with_capacity(tag, config, 2)
    }

    fn start_with_capacity(tag: &str, config: ServerConfig, capacity: usize) -> Self {
        let path = create_tiny_model_with_context(tag, 256);
        let model = Model::load(
            &path,
            RuntimeConfig {
                backend: ns_core::BackendKind::CpuScalar,
                kv_cache_dtype: ns_core::DType::F32,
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
                    max_model_sessions: capacity,
                    ..config
                },
            )
            .unwrap(),
        );
        let copy = server.clone();
        let worker = Some(std::thread::spawn(move || copy.serve_forever().unwrap()));
        Self {
            server,
            worker,
            path,
        }
    }
    fn http(&self, method: &str, path: &str, body: &str) -> (u16, JsonValue) {
        let req = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let response = http_request(self.server.local_addr(), &req);
        let (header, data) = response.split_once("\r\n\r\n").unwrap();
        (
            header.split_whitespace().nth(1).unwrap().parse().unwrap(),
            JsonValue::parse(data).unwrap(),
        )
    }
    fn expect(&self, method: &str, path: &str, body: &str, code: u16) -> JsonValue {
        let (actual, json) = self.http(method, path, body);
        assert_eq!(actual, code, "{path}: {json:?}");
        json
    }
    fn stop(&mut self) {
        self.server.shutdown_handle().store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            worker.join().unwrap();
        }
    }
}
impl Drop for Daemon {
    fn drop(&mut self) {
        self.stop();
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_file(self.path.with_file_name("tokenizer.bin"));
        let _ = std::fs::remove_dir(self.path.parent().unwrap());
    }
}

#[test]
fn named_sessions_share_weights_consume_separate_history_and_bound_capacity() {
    let d = Daemon::start(
        "named_multi",
        ServerConfig {
            api_key: Some("test".into()),
            ..Default::default()
        },
    );
    const NEW: &str = "/v1/sessions";
    let unauthorized = http_request(
        d.server.local_addr(),
        "GET /v1/sessions HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    assert!(unauthorized.starts_with("HTTP/1.1 401"));
    let origin = http_request(
        d.server.local_addr(),
        "GET /v1/sessions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer test\r\nOrigin: https://untrusted.invalid\r\n\r\n",
    );
    assert!(origin.starts_with("HTTP/1.1 403"));
    let (a, b) = std::thread::scope(|s| {
        let first = s.spawn(|| d.expect("POST", NEW, "{}", 201));
        let second = d.expect("POST", NEW, "", 201);
        (first.join().unwrap(), second)
    });
    let a = a.get("id").unwrap().as_str().unwrap();
    let b = b.get("id").unwrap().as_str().unwrap();
    assert_ne!(a, b);
    d.expect("POST", NEW, "{}", 503);
    assert_eq!(
        d.expect("GET", NEW, "", 200)
            .get("data")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        2
    );
    d.expect(
        "POST",
        &format!("{NEW}/{a}/turn"),
        r#"{"prompt":"private","max_tokens":0}"#,
        400,
    );
    let ha = format!("{NEW}/{a}/turn");
    let hb = format!("{NEW}/{b}/turn");
    let initial = r#"{"prompt":"first","max_tokens":1}"#;
    let ask = r#"{"prompt":"x","max_tokens":1}"#;
    assert_eq!(
        d.expect("POST", &ha, initial, 200)
            .get("turns")
            .unwrap()
            .as_usize(),
        Some(1)
    );
    let (second, isolated) = std::thread::scope(|s| {
        let t = s.spawn(|| d.expect("POST", &ha, ask, 200));
        let other = d.expect("POST", &hb, ask, 200);
        (t.join().unwrap(), other)
    });
    assert_eq!(second.get("turns").unwrap().as_usize(), Some(2));
    assert_eq!(isolated.get("turns").unwrap().as_usize(), Some(1));
    fn n(j: &JsonValue) -> usize {
        j.get("usage")
            .unwrap()
            .get("prompt_tokens")
            .unwrap()
            .as_usize()
            .unwrap()
    }
    assert!(
        n(&second) > n(&isolated),
        "actual model prompt must include only the selected session's history"
    );
    let status = d.expect("GET", "/health", "", 200);
    let metric = |name| status.get(name).unwrap().as_u64().unwrap();
    assert_eq!(metric("active_model_sessions"), 2);
    assert_eq!(metric("model_loads_total"), 1);
    assert_eq!(metric("model_sessions_opened_total"), 2);
    println!(
        "named model-backed HTTP fixture: sessions=2 loads=1 rss_bytes={} prompt_tokens_with_history={} fresh_prompt_tokens={}",
        metric("rss_bytes"),
        n(&second),
        n(&isolated)
    );
    assert_eq!(
        d.expect("POST", &format!("{NEW}/{b}/cancel"), "{}", 200)
            .get("cancelled")
            .unwrap()
            .as_bool(),
        Some(false)
    );
    d.expect("DELETE", &format!("{NEW}/{a}"), "", 200);
    d.expect("POST", &ha, ask, 404);
    let c = d.expect("POST", NEW, "{}", 201);
    assert_ne!(Some(a), c.get("id").unwrap().as_str());
    d.expect("POST", "/v1/models/unload", "", 200);
    assert_eq!(
        d.expect("GET", NEW, "", 200)
            .get("data")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        0
    );
    d.expect("POST", NEW, "", 503);
    d.expect("POST", "/v1/models/reload", "", 200);
    d.expect("POST", NEW, "", 201);
}

#[test]
fn named_cancel_delete_shutdown_linearize_against_active_turn() {
    let mut d = Daemon::start("named_cancel", Default::default());
    d.expect("POST", "/v1/sessions", "", 201);
    d.expect("POST", "/v1/sessions", "", 201);
    {
        // Hold the real turn admission guard rather than timing a fast tiny model.
        let mut a = Work::begin(&d.server.state, 1).unwrap();
        let mut b = Work::begin(&d.server.state, 2).unwrap();
        d.expect("POST", "/v1/sessions/s-1/turn", r#"{"prompt":"x"}"#, 409);
        let out = d.expect("POST", "/v1/sessions/s-1/cancel", "", 200);
        assert_eq!(out.get("cancelled").unwrap().as_bool(), Some(true));
        assert!(a.token.is_cancelled());
        assert!(!b.token.is_cancelled());
        assert!(!a.finish(|| panic!("cancelled turn committed")));
        assert!(b.finish(|| {}));
    }
    d.expect(
        "POST",
        "/v1/sessions/s-1/turn",
        r#"{"prompt":"after cancel","max_tokens":1}"#,
        200,
    );
    {
        let mut active = Work::begin(&d.server.state, 1).unwrap();
        d.expect("DELETE", "/v1/sessions/s-1", "", 200);
        assert!(active.token.is_cancelled());
        assert!(!active.finish(|| panic!("deleted turn committed")));
        // Removal does not prematurely return a worker's live KV permit.
        d.expect("POST", "/v1/sessions", "{}", 503);
    }
    d.expect("POST", "/v1/sessions", "{}", 201);
    let copy = d.server.clone();
    let mut work = Work::begin(&copy.state, 3).unwrap();
    d.stop();
    assert!(work.token.is_cancelled());
    assert!(!work.finish(|| panic!("shutdown turn committed")));
    drop(work);
    assert!(!d.server.state.status().loaded);
}

#[test]
fn idle_eviction_preserves_pinned_session_then_unloads_without_health_keepalive() {
    let d = Daemon::start(
        "named_idle",
        ServerConfig {
            model_idle_timeout: Some(Duration::from_secs(2)),
            ..Default::default()
        },
    );
    d.expect("POST", "/v1/sessions", "", 201);
    // Exercise the scheduled eviction policy deterministically before the
    // real accept-loop deadline (no sleeping for a pinned session).
    {
        let mut life = d.server.state.lifecycle.lock().unwrap();
        life.last_use = Instant::now() - Duration::from_secs(10);
    }
    d.server.state.evict_if_idle(Duration::from_secs(2));
    assert!(d.server.state.status().loaded);
    d.expect("DELETE", "/v1/sessions/s-1", "", 200);
    assert!(d.server.state.status().loaded);
    {
        let mut life = d.server.state.lifecycle.lock().unwrap();
        life.last_use = Instant::now() - Duration::from_secs(10);
    }
    let deadline = Instant::now() + Duration::from_secs(3);
    while d
        .expect("GET", "/health", "", 200)
        .get("model_loaded")
        .unwrap()
        .as_bool()
        == Some(true)
    {
        assert!(
            Instant::now() < deadline,
            "accept loop didn't evict the idle model"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    d.expect("POST", "/v1/models/reload", "", 200);
    assert_eq!(d.server.state.status().loads, 2);
}

#[test]
fn named_sessions_reject_nonlocal_or_ambiguous_host_authority() {
    let d = Daemon::start(
        "named_host",
        ServerConfig {
            api_key: Some("test".into()),
            ..Default::default()
        },
    );
    let addr = d.server.local_addr();
    for header in [
        "Host: rebind.invalid\r\n".to_owned(),
        "".to_owned(),
        format!(
            "Host: localhost:{}\r\n",
            if addr.port() == 1 { 2 } else { 1 }
        ),
        "Host: localhost\r\nHost: rebind.invalid\r\n".to_owned(),
    ] {
        let response = http_request(
            addr,
            &format!("GET /v1/sessions HTTP/1.1\r\n{header}Authorization: Bearer test\r\n\r\n"),
        );
        assert!(
            response.starts_with("HTTP/1.1 403") || response.starts_with("HTTP/1.1 400"),
            "{response}"
        );
    }
    let response = http_request(
        addr,
        &format!(
            "GET /v1/sessions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer test\r\n\r\n",
            addr.port()
        ),
    );
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    assert!(allowed_named_host("[::1]", addr));
    assert!(!allowed_named_host("localhost@rebind.invalid", addr));
    assert!(!allowed_named_host("127.1", addr));
}

#[test]
fn named_stream_emits_real_chunks_commits_once_and_cancel_does_not_append() {
    let d = Daemon::start("named_stream", ServerConfig::default());
    let created = d.expect("POST", "/v1/sessions", "{}", 201);
    let id = created.get("id").unwrap().as_str().unwrap();
    let body = r#"{"prompt":"stream this","max_tokens":3}"#;
    let path = format!("/v1/sessions/{id}/stream");
    d.expect("POST", &path, r#"{"prompt":"x","max_tokens":0}"#, 400);
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let wire = http_request(d.server.local_addr(), &request);
    let (header, events) = wire.split_once("\r\n\r\n").unwrap();
    assert!(header.starts_with("HTTP/1.1 200") && header.contains("text/event-stream"));
    let mut chunks = String::new();
    let mut result = None;
    let mut done = 0;
    for line in events
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
    {
        if line == "[DONE]" {
            done += 1;
            continue;
        }
        let event = JsonValue::parse(line).unwrap();
        match event.get("object").unwrap().as_str().unwrap() {
            "session.turn.chunk" => {
                assert!(result.is_none());
                let txt = event.get("choices").unwrap().as_array().unwrap()[0]
                    .get("delta")
                    .unwrap()
                    .get("content")
                    .unwrap()
                    .as_str()
                    .unwrap();
                chunks.push_str(txt);
            }
            "session.turn.result" => {
                assert!(result.is_none());
                result = Some(event.get("result").unwrap().clone());
            }
            other => panic!("unexpected event: {other}"),
        }
    }
    let result = result.unwrap();
    assert_eq!(done, 1);
    assert_eq!(result.get("turns").unwrap().as_usize(), Some(1));
    assert_eq!(result.get("text").unwrap().as_str(), Some(chunks.as_str()));
    assert_eq!(prefix_usage(&result).1, 0);
    assert!(
        result
            .get("timings")
            .unwrap()
            .get("prefill_ms")
            .unwrap()
            .as_f64()
            .unwrap()
            >= 0.0
    );
    assert!(
        result
            .get("usage")
            .unwrap()
            .get("completion_tokens")
            .unwrap()
            .as_usize()
            .unwrap()
            > 0
    );
    // Deterministically simulate write failure after the first real chunk.
    // This tests the same callback path used by a disconnected streaming client.
    let mut observed = false;
    let refused = turn(
        &d.server.state,
        parse_id(id).unwrap(),
        body,
        &d.server.metrics,
        &d.server.shutdown,
        |event| match event {
            TurnEvent::Start => true,
            TurnEvent::Chunk(_) => {
                observed = true;
                false
            }
        },
    );
    assert!(observed, "fixture did not emit a chunk");
    assert!(matches!(refused, Err(Failure::Cancelled)));
    let next = d.expect("POST", &format!("/v1/sessions/{id}/turn"), body, 200);
    assert_eq!(
        next.get("turns").unwrap().as_usize(),
        Some(2),
        "cancelled turn must not commit"
    );
    assert_eq!(
        prefix_usage(&next).1,
        0,
        "cancelled work invalidates prefix eligibility"
    );
    assert!(d.server.metrics.requests_cancelled.load(Ordering::Relaxed) >= 1);
    d.expect("DELETE", &format!("/v1/sessions/{id}"), "", 200);
    assert_eq!(d.server.state.status().active, 0);
}

#[test]
fn explicit_snapshot_is_bounded_and_restores_history_to_fresh_session() {
    let d = Daemon::start("named_snapshot", ServerConfig::default());
    d.expect("POST", "/v1/sessions", "{}", 201);
    d.expect(
        "POST",
        "/v1/sessions/s-1/turn",
        r#"{"prompt":"first memory","max_tokens":1}"#,
        200,
    );
    let wire = http_request(
        d.server.local_addr(),
        "GET /v1/sessions/s-1/snapshot HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    let (header, snapshot) = wire.split_once("\r\n\r\n").unwrap();
    assert!(header.starts_with("HTTP/1.1 200"));
    assert_eq!(parse_snapshot(snapshot).unwrap()[0].0, "first memory");
    d.expect("DELETE", "/v1/sessions/s-1", "", 200);
    for invalid in [
        r#"{"format":"bad","turns":[]}"#,
        r#"{"format":"ns-session-history-v1","turns":[{"user":"","assistant":"x"}]}"#,
        r#"{"format":"ns-session-history-v1","turns":[],"turns":[]}"#,
    ] {
        d.expect("POST", "/v1/sessions/restore", invalid, 400);
    }
    let restored = d.expect("POST", "/v1/sessions/restore", snapshot, 201);
    let id = restored.get("id").unwrap().as_str().unwrap();
    assert_ne!(id, "s-1");
    let next = d.expect(
        "POST",
        &format!("/v1/sessions/{id}/turn"),
        r#"{"prompt":"again","max_tokens":1}"#,
        200,
    );
    assert_eq!(next.get("turns").unwrap().as_usize(), Some(2));
    d.expect("DELETE", &format!("/v1/sessions/{id}"), "", 200);
    assert_eq!(d.server.state.status().active, 0);
}

fn prefix_usage(j: &JsonValue) -> (usize, usize, usize) {
    let usage = j.get("usage").unwrap();
    let n = |name| usage.get(name).unwrap().as_usize().unwrap();
    let total = n("prompt_tokens");
    let reused = n("reused_prefix_tokens");
    let suffix = n("prefilled_suffix_tokens");
    assert_eq!(total, reused + suffix);
    assert!(suffix > 0);
    (total, reused, suffix)
}

#[test]
fn named_private_prefix_reuses_exact_tokens_and_matches_fresh_restored_history() {
    let d = Daemon::start("named_prefix", ServerConfig::default());
    d.expect("POST", "/v1/sessions", "{}", 201);
    let first = d.expect(
        "POST",
        "/v1/sessions/s-1/turn",
        r#"{"prompt":"alpha private note","max_tokens":3}"#,
        200,
    );
    let (total, reused, _) = prefix_usage(&first);
    assert!(total >= 64);
    assert_eq!(reused, 0);
    let wire = http_request(
        d.server.local_addr(),
        "GET /v1/sessions/s-1/snapshot HTTP/1.1\r\nHost: localhost\r\n\r\n",
    );
    let (header, snapshot) = wire.split_once("\r\n\r\n").unwrap();
    assert!(header.starts_with("HTTP/1.1 200"));
    d.expect("POST", "/v1/sessions/restore", snapshot, 201);
    let ask = r#"{"prompt":"repeat the note","max_tokens":3}"#;
    let (warm, cold) = std::thread::scope(|s| {
        let warm = s.spawn(|| d.expect("POST", "/v1/sessions/s-1/turn", ask, 200));
        let cold = s.spawn(|| d.expect("POST", "/v1/sessions/s-2/turn", ask, 200));
        (warm.join().unwrap(), cold.join().unwrap())
    });
    for response in [&warm, &cold] {
        let t = response
            .get("timings")
            .expect("native runtime timing object");
        let metric = |key| t.get(key).unwrap().as_f64().unwrap();
        for key in ["prefill_ms", "decode_ms", "ttft_ms", "total_ms"] {
            let time = metric(key);
            assert!(time.is_finite() && time >= 0.0, "{key}={time}");
        }
        assert!(metric("total_ms") >= metric("prefill_ms"));
        assert!(metric("ttft_ms") >= metric("prefill_ms"));
    }
    let (warm_total, warm_reused, warm_suffix) = prefix_usage(&warm);
    let (cold_total, cold_reused, _) = prefix_usage(&cold);
    assert_eq!(
        cold_reused, 0,
        "restoration cannot share another session's private KV"
    );
    assert!(warm_reused >= 64 && warm_suffix >= 2);
    assert_eq!(warm_total, cold_total);
    assert_eq!(warm.get("text"), cold.get("text"));
    assert_eq!(warm.get("turns"), cold.get("turns"));
    assert_eq!(
        warm.get("usage").unwrap().get("completion_tokens"),
        cold.get("usage").unwrap().get("completion_tokens")
    );
    println!(
        "named HTTP prefix reuse: prompt={warm_total} reused={warm_reused} suffix={warm_suffix} cold_reused={cold_reused}"
    );
    let forced = d.expect(
        "POST",
        "/v1/sessions/s-1/turn",
        r#"{"prompt":"keep going","max_tokens":3,"reuse_prefix":false}"#,
        200,
    );
    assert_eq!(prefix_usage(&forced).1, 0);
    d.expect(
        "POST",
        "/v1/sessions/s-1/turn",
        r#"{"prompt":"invalid","reuse_prefix":"false"}"#,
        400,
    );
}

#[test]
fn abandoned_named_lease_parks_then_resumes_without_losing_history() {
    let d = Daemon::start_with_capacity(
        "named_park",
        ServerConfig {
            named_session_idle_timeout: Duration::from_secs(60),
            ..Default::default()
        },
        1,
    );
    let path = "/v1/sessions/s-1/turn";
    let snap = "/v1/sessions/s-1/snapshot";
    d.expect("POST", "/v1/sessions", "", 201);
    d.expect(
        "POST",
        path,
        r#"{"prompt":"only first session","max_tokens":1}"#,
        200,
    );
    let history = d.expect("GET", snap, "", 200);

    // HTTP clients disconnect after every response, so a connection close
    // cannot itself mean "delete this conversation". Test the deterministic
    // clock boundary while an active turn owns the real lease first.
    let mut held = Work::begin(&d.server.state, 1).unwrap();
    let future = Instant::now() + Duration::from_secs(120);
    d.server
        .state
        .park_idle_named_sessions(future, Duration::from_secs(60));
    assert_eq!(d.server.state.status().active, 1);
    assert!(held.finish(|| {}));
    drop(held);

    // Backdate only this activity, then let the actual accept loop park it.
    // No fixed sleep proportional to the configured production timeout.
    {
        let mut life = d.server.state.lifecycle.lock().unwrap();
        life.named.entries.get_mut(&1).unwrap().last_use =
            Instant::now() - Duration::from_secs(120);
    }
    let deadline = Instant::now() + Duration::from_secs(3);
    while d.server.state.status().active != 0 {
        assert!(
            Instant::now() < deadline,
            "abandoned lease still occupies capacity"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(d.expect("GET", snap, "", 200), history);
    assert_eq!(
        d.server.state.status().active,
        0,
        "snapshot must not reserve KV"
    );

    // Another client can now infer, and a distinct named conversation may
    // occupy the single slot. Resuming the parked ID fails without history loss.
    d.expect(
        "POST",
        "/v1/completions",
        r#"{"prompt":"second client","max_tokens":1}"#,
        200,
    );
    d.expect("POST", "/v1/sessions", "", 201);
    let busy = d.expect("POST", path, r#"{"prompt":"retry","max_tokens":1}"#, 503);
    assert_eq!(
        busy.get("error").unwrap().get("code").unwrap().as_str(),
        Some("model_busy")
    );
    assert_eq!(d.expect("GET", snap, "", 200), history);
    d.expect(
        "POST",
        "/v1/sessions/s-2/turn",
        r#"{"prompt":"other session","max_tokens":1}"#,
        200,
    );
    d.expect("DELETE", "/v1/sessions/s-2", "", 200);
    let resumed = d.expect("POST", path, r#"{"prompt":"resume","max_tokens":1}"#, 200);
    assert_eq!(resumed.get("turns").unwrap().as_usize(), Some(2));
    assert_eq!(
        resumed
            .get("usage")
            .unwrap()
            .get("reused_prefix_tokens")
            .unwrap()
            .as_usize(),
        Some(0),
        "parked session must prefill cold, not reuse another client's cache"
    );
    let saved = d.expect("GET", snap, "", 200);
    let turns = saved.get("turns").unwrap().as_array().unwrap();
    assert_eq!(
        turns[0].get("user").unwrap().as_str(),
        Some("only first session")
    );
    assert_eq!(turns[1].get("user").unwrap().as_str(), Some("resume"));
    assert_eq!(d.server.state.status().loads, 1);

    // Optional idle weights eviction must not delete parked text histories.
    d.server.state.park_idle_named_sessions(
        Instant::now() + Duration::from_secs(120),
        Duration::from_secs(60),
    );
    {
        let mut life = d.server.state.lifecycle.lock().unwrap();
        life.last_use = Instant::now() - Duration::from_secs(10);
    }
    d.server.state.evict_if_idle(Duration::from_secs(2));
    assert!(!d.server.state.status().loaded);
    assert_eq!(d.expect("GET", snap, "", 200), saved);
    d.expect("POST", path, r#"{"prompt":"waiting","max_tokens":1}"#, 503);
    d.expect("POST", "/v1/models/reload", "", 200);
    assert_eq!(d.expect("GET", snap, "", 200), saved);
    let after_reload = d.expect(
        "POST",
        path,
        r#"{"prompt":"after reload","max_tokens":1}"#,
        200,
    );
    assert_eq!(after_reload.get("turns").unwrap().as_usize(), Some(3));

    // Explicit unload still invalidates named handles, unlike automatic idle
    // eviction. Sessions contain no persistent disk data.
    d.expect("POST", "/v1/models/unload", "", 200);
    d.expect("GET", snap, "", 404);
}

#[test]
fn reload_while_loading_preserves_parked_history_and_counters() {
    let d = Daemon::start_with_capacity("named_reload_busy", Default::default(), 1);
    let path = "/v1/sessions/s-1/turn";
    let snap = "/v1/sessions/s-1/snapshot";
    d.expect("POST", "/v1/sessions", "", 201);
    d.expect(
        "POST",
        path,
        r#"{"prompt":"committed before reload","max_tokens":1}"#,
        200,
    );
    let saved = d.expect("GET", snap, "", 200);
    d.server.state.park_idle_named_sessions(
        Instant::now() + Duration::from_secs(120),
        Duration::from_secs(60),
    );
    d.server.state.evict_if_idle(Duration::ZERO);

    // Hold the transition in exactly the window where a first reload is
    // loading outside the mutex. Avoid depending on the fixture load speed.
    {
        let mut life = d.server.state.lifecycle.lock().unwrap();
        assert!(matches!(life.state, LifecycleState::Unloaded));
        life.state = LifecycleState::Loading;
    }
    let before = d.server.state.status();
    let busy = d.expect("POST", "/v1/models/reload", "", 503);
    assert_eq!(
        busy.get("error").unwrap().get("code").unwrap().as_str(),
        Some("model_busy")
    );
    assert_eq!(d.expect("GET", snap, "", 200), saved);
    let after = d.server.state.status();
    assert_eq!(after.name, "loading");
    assert_eq!(after.active, 0);
    assert_eq!(after.loads, before.loads);
    assert_eq!(after.sessions_opened, before.sessions_opened);

    // Complete the staged transition as a failed load, then retry normally.
    // The real HTTP reload must retain the saved conversation and admit it.
    {
        let mut life = d.server.state.lifecycle.lock().unwrap();
        assert!(matches!(life.state, LifecycleState::Loading));
        life.state = LifecycleState::Unloaded;
    }
    d.expect("POST", "/v1/models/reload", "", 200);
    assert_eq!(d.expect("GET", snap, "", 200), saved);
    let resumed = d.expect(
        "POST",
        path,
        r#"{"prompt":"committed after reload","max_tokens":1}"#,
        200,
    );
    assert_eq!(resumed.get("turns").unwrap().as_usize(), Some(2));
    assert_eq!(d.server.state.status().loads, before.loads + 1);
}

#[test]
fn parked_history_limit_refuses_new_id_without_eviction_or_model_allocation() {
    let d = Daemon::start_with_capacity("named_limit", Default::default(), 1);
    d.expect("POST", "/v1/sessions", "", 201);
    d.server.state.park_idle_named_sessions(
        Instant::now() + Duration::from_secs(120),
        Duration::from_secs(60),
    );
    let previous = d.server.state.status().sessions_opened;

    // Fill only the bounded metadata table; no dozens of model initializations.
    {
        let mut life = d.server.state.lifecycle.lock().unwrap();
        for id in 2..=MAX_NAMED_SESSIONS as u64 {
            life.named.entries.insert(
                id,
                Entry {
                    ctx: Arc::new(Mutex::new(Context {
                        lease: None,
                        turns: Vec::new(),
                    })),
                    running: None,
                    last_use: Instant::now(),
                },
            );
        }
        life.named.next_id = MAX_NAMED_SESSIONS as u64;
    }
    let reply = d.expect("POST", "/v1/sessions", "", 503);
    assert_eq!(
        reply.get("error").unwrap().get("code").unwrap().as_str(),
        Some("session_limit")
    );
    assert_eq!(d.server.state.status().sessions_opened, previous);
    d.expect("GET", "/v1/sessions/s-1/snapshot", "", 200);
    d.expect("DELETE", "/v1/sessions/s-2", "", 200);
    let next = d.expect("POST", "/v1/sessions", "", 201);
    assert_eq!(next.get("id").unwrap().as_str(), Some("s-65"));
}

#[test]
fn unload_during_active_named_turn_reaps_drained_model_and_rejects_bad_local_api_key() {
    let d = Daemon::start_with_capacity("named_unload_reap", Default::default(), 1);
    d.expect("POST", "/v1/sessions", "", 201);

    // Simulate an active named turn racing with explicit model unload.
    {
        let _reap = ReapOnDrop(&d.server.state);
        let mut work = Work::begin(&d.server.state, 1).unwrap();
        let ctx_ref = work.ctx.clone();
        let _ctx = ctx_ref.lock().unwrap();
        let unloaded = d.expect("POST", "/v1/models/unload", "", 200);
        assert_eq!(unloaded.get("status").unwrap().as_str(), Some("draining"));
        assert!(work.token.is_cancelled());
        assert!(!work.finish(|| panic!("unloaded turn must not commit")));
    }
    // Without calling /health or any other endpoint, ReapOnDrop must have
    // transitioned LifecycleState::Draining -> Unloaded immediately.
    {
        let life = d.server.state.lifecycle.lock().unwrap();
        assert!(
            matches!(life.state, LifecycleState::Unloaded),
            "drained model stayed pinned after active named turn exited"
        );
    }

    // Invalid API keys must be refused on loopback as well as non-loopback.
    let bad_path = create_tiny_model_with_context("named_bad_key", 64);
    let model = Model::load(
        &bad_path,
        RuntimeConfig {
            backend: ns_core::BackendKind::CpuScalar,
            kv_cache_dtype: ns_core::DType::F32,
            num_threads: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    for bad in ["", "has space", "bad\r\nheader", "non-ascii-\u{e9}"] {
        let err = InferenceServer::bind(
            model.clone(),
            ServerConfig {
                port: 0,
                api_key: Some(bad.into()),
                ..Default::default()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains("api_key"), "{bad:?}: {err}");
    }
    let _ = std::fs::remove_file(&bad_path);
    let _ = std::fs::remove_file(bad_path.with_file_name("tokenizer.bin"));
    let _ = std::fs::remove_dir(bad_path.parent().unwrap());
}
