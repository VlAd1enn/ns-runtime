//! End-to-end HTTP/SSE integration tests for `ns-server`.

use std::sync::atomic::Ordering;
use std::thread;

use ns_core::RuntimeConfig;
use ns_runtime::Model;
use ns_server::{InferenceServer, ServerConfig};
mod common;
use common::{create_tiny_model, http_request};

#[test]
fn server_endpoints_sse_auth_and_security_guards() {
    let wp = create_tiny_model("e2e");
    let model = Model::load(&wp, RuntimeConfig::default()).unwrap();

    // Non-localhost without api_key must be rejected!
    let bad_cfg = ServerConfig {
        host: "0.0.0.0".into(),
        port: 0,
        api_key: None,
        ..ServerConfig::default()
    };
    assert!(InferenceServer::bind(model.clone(), bad_cfg).is_err());

    let cfg = ServerConfig {
        host: "127.0.0.1".into(),
        port: 0,
        api_key: Some("secret-token".into()),
        model_alias: "rustai-tiny".into(),
        ..ServerConfig::default()
    };
    let server = InferenceServer::bind(model, cfg).unwrap();
    let addr = server.local_addr();
    let stop = server.shutdown_handle();

    let handle = thread::spawn(move || {
        let _ = server.serve_forever();
    });

    // 1. GET /health & GET /version (no auth required)
    let r_health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(
        r_health.contains("200 OK")
            && r_health.contains("\"status\":\"ok\"")
            && r_health.contains("\"model_loaded\":true")
    );

    let ready = http_request(addr, "GET /ready HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(
        ready.contains("200 OK")
            && ready.contains(r#""ready":true"#)
            && ready.contains(r#""max_model_sessions":1"#)
    );
    let r_ver = http_request(addr, "GET /version HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(r_ver.contains("200 OK") && r_ver.contains("\"runtime\":\"neural_systems\""));

    // 2. GET /v1/models without auth -> 401 structured OpenAI error
    let r_unauth = http_request(addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(
        r_unauth.contains("401 Unauthorized") && r_unauth.contains("\"code\":\"unauthorized\"")
    );

    // 3. GET /v1/models and GET /v1/models/{id} with Bearer auth
    let r_models = http_request(
        addr,
        "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\n\r\n",
    );
    assert!(r_models.contains("200 OK") && r_models.contains("rustai-tiny"));

    let r_model_one = http_request(
        addr,
        "GET /v1/models/rustai-tiny HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\n\r\n",
    );
    assert!(r_model_one.contains("200 OK") && r_model_one.contains("\"object\":\"model\""));

    let r_model_404 = http_request(
        addr,
        "GET /v1/models/does-not-exist HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\n\r\n",
    );
    assert!(r_model_404.contains("404 Not Found") && r_model_404.contains("model_not_found"));

    // 4. POST /v1/chat/completions (JSON) & unknown model guard
    let bad_model_body = r#"{"model":"wrong-model","messages":[{"role":"user","content":"hi"}]}"#;
    let bad_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Length: {}\r\n\r\n{}",
        bad_model_body.len(),
        bad_model_body
    );
    let r_bad_model = http_request(addr, &bad_req);
    assert!(r_bad_model.contains("404 Not Found") && r_bad_model.contains("model_not_found"));

    let body = r#"{"model":"rustai-tiny","messages":[{"role":"user","content":"hi"}],"max_tokens":6,"temperature":0.0}"#;
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    let r_chat = http_request(addr, &req);
    assert!(
        r_chat.contains("200 OK")
            && r_chat.contains("chat.completion")
            && r_chat.contains("\"usage\":")
    );

    let post_chat = |body: &str| {
        let request = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        http_request(addr, &request)
    };
    let modern = post_chat(
        r#"{"model":"rustai-tiny","messages":[{"role":"developer","content":"Answer briefly."},{"role":"user","content":[{"type":"text","text":"hi"}]}],"max_completion_tokens":1,"temperature":0}"#,
    );
    assert!(modern.starts_with("HTTP/1.1 200 OK"), "{modern}");
    let payload = ns_core::JsonValue::parse(modern.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert!(
        payload
            .get("usage")
            .unwrap()
            .get("completion_tokens")
            .unwrap()
            .as_usize()
            .unwrap()
            <= 1
    );

    // Rejections occur before opening a model session. Unsupported structured
    // output/tools/multiple choices never quietly trigger ordinary generation.
    let sessions_opened = || {
        let health = http_request(addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        ns_core::JsonValue::parse(health.split_once("\r\n\r\n").unwrap().1)
            .unwrap()
            .get("model_sessions_opened_total")
            .unwrap()
            .as_u64()
            .unwrap()
    };
    let before_invalid = sessions_opened();
    for invalid in [
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2,"max_completion_tokens":1}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"max_completion_tokens":4097}"#,
        r#"{"model":123,"messages":[{"role":"user","content":"hi"}]}"#,
        r#"{"messages":null}"#,
        r#"{"messages":[{"role":"user","content":null}]}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"n":2}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"tool_choice":"required"}"#,
        r#"{"messages":[{"role":"user","content":"hi"}],"temperature":1e300,"stream":true}"#,
    ] {
        let rejected = post_chat(invalid);
        assert!(
            rejected.starts_with("HTTP/1.1 400 Bad Request"),
            "{rejected}"
        );
        assert!(!rejected.contains("text/event-stream"));
    }
    assert_eq!(sessions_opened(), before_invalid);

    // 5. POST /v1/chat/completions (SSE stream: true)
    let sse_body = r#"{"model":"rustai-tiny","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
    let sse_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Length: {}\r\n\r\n{}",
        sse_body.len(),
        sse_body
    );
    let r_sse = http_request(addr, &sse_req);
    assert!(r_sse.contains("text/event-stream") && r_sse.contains("data: [DONE]"));

    let events = |response: &str| -> Vec<ns_core::JsonValue> {
        let (_, body) = response.split_once("\r\n\r\n").expect("HTTP headers");
        let mut frames: Vec<_> = body.trim_end().split("\n\n").collect();
        assert_eq!(frames.pop(), Some("data: [DONE]"));
        frames
            .iter()
            .map(|frame| {
                ns_core::JsonValue::parse(frame.strip_prefix("data: ").expect("SSE frame"))
                    .expect("valid event JSON")
            })
            .collect()
    };
    let chat_frames = events(&r_sse);
    let first_choice = |event: &ns_core::JsonValue| -> ns_core::JsonValue {
        event.get("choices").unwrap().as_array().unwrap()[0].clone()
    };
    assert_eq!(
        first_choice(&chat_frames[0])
            .get("delta")
            .unwrap()
            .get("role")
            .unwrap()
            .as_str(),
        Some("assistant")
    );
    let chat_id = chat_frames[0].get("id").unwrap();
    assert!(
        chat_frames
            .iter()
            .all(|v| v.get("id") == Some(chat_id) && v.get("usage").is_none())
    );
    assert!(
        first_choice(chat_frames.last().unwrap())
            .get("finish_reason")
            .unwrap()
            .as_str()
            .is_some()
    );

    let do_completion = |body: &str| {
        http_request(
            addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Length: {}\r\n\r\n{}",
                body.len(),
                body
            ),
        )
    };
    let text_sse = do_completion(
        r#"{"prompt":"test","stream":true,"max_tokens":2,"stream_options":{"include_usage":true}}"#,
    );
    let text_frames = events(&text_sse);
    let (usage, choices) = text_frames.split_last().unwrap();
    assert_ne!(usage.get("id").unwrap(), chat_id);
    assert!(usage.get("choices").unwrap().as_array().unwrap().is_empty());
    assert!(
        usage
            .get("usage")
            .unwrap()
            .get("total_tokens")
            .unwrap()
            .as_usize()
            .is_some()
    );
    let last = first_choice(choices.last().unwrap());
    assert_eq!(last.get("text").unwrap().as_str(), Some(""));
    assert!(last.get("finish_reason").unwrap().as_str().is_some());
    assert!(
        choices
            .iter()
            .all(|v| v.get("usage") == Some(&ns_core::JsonValue::Null))
    );
    for body in [
        r#"{"prompt":"test","stream":"yes"}"#,
        r#"{"prompt":"test","stream_options":{"include_usage":true}}"#,
        r#"{"prompt":"test","stream":true,"stream_options":{"include_usage":1}}"#,
    ] {
        let rejected = do_completion(body);
        assert!(
            rejected.contains("400 Bad Request") && rejected.contains("invalid_stream_options")
        );
        assert!(!rejected.contains("text/event-stream"));
    }

    let do_task = |body: &str| {
        http_request(
            addr,
            &format!(
                "POST /v1/tasks HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        )
    };
    let task = do_task(
        r#"{"model":"rustai-tiny","steps":[{"instruction":"A","max_tokens":3,"candidates":2},{"instruction":"B","include_previous":true,"max_tokens":3}],"temperature":0.0}"#,
    );
    assert!(task.starts_with("HTTP/1.1 200 OK"), "{task}");
    let result = ns_core::JsonValue::parse(task.split_once("\r\n\r\n").unwrap().1).unwrap();
    assert_eq!(
        result.get("object").and_then(ns_core::JsonValue::as_str),
        Some("task")
    );
    assert_eq!(
        result
            .get("steps_completed")
            .and_then(ns_core::JsonValue::as_usize),
        Some(2)
    );
    assert_eq!(
        result
            .get("candidates_generated")
            .and_then(ns_core::JsonValue::as_usize),
        Some(3)
    );
    assert!(
        result
            .get("generated_tokens")
            .and_then(ns_core::JsonValue::as_usize)
            .unwrap()
            <= 9
    );
    assert_eq!(
        result
            .get("verified_steps")
            .and_then(ns_core::JsonValue::as_usize),
        Some(0)
    );

    let impossible = do_task(
        r#"{"steps":[{"instruction":"Answer","max_tokens":1,"verification":{"integer":9223372036854775807}}]}"#,
    );
    assert!(
        impossible.contains("422 Unprocessable Entity")
            && impossible.contains("verification_failed"),
        "{impossible}"
    );
    for invalid in [
        r#"{"steps":[{"instruction":"A","max_tokens":4}],"memory_path":"C:/private.txt"}"#,
        r#"{"steps":[{"instruction":"A","max_tokens":4,"command":"run"}]}"#,
        r#"{"steps":[{"instruction":"A","max_tokens":4,"candidates":9}]}"#,
        r#"{"steps":[{"instruction":"A","max_tokens":256,"candidates":8}]}"#,
        r#"{"steps":[{"instruction":"A","max_tokens":1.5}]}"#,
        r#"{"steps":[{"instruction":"A","max_tokens":4,"include_previous":true}]}"#,
        r#"{"steps":[{"instruction":"A","max_tokens":4}],"stream":true}"#,
    ] {
        let rejected = do_task(invalid);
        assert!(
            rejected.contains("400 Bad Request") && rejected.contains("invalid_task"),
            "{rejected}"
        );
    }
    let foreign = http_request(
        addr,
        "POST /v1/models/unload HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nOrigin: https://example.invalid\r\nContent-Length: 0\r\n\r\n",
    );
    assert!(foreign.contains("403 Forbidden") && foreign.contains("origin_forbidden"));
    assert!(!foreign.contains("Access-Control-Allow-Origin: *"));
    let still_ready = http_request(addr, "GET /ready HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(still_ready.starts_with("HTTP/1.1 200 OK"));

    // 6. POST /v1/models/unload -> inference returns 503 model_unloaded -> POST /v1/models/reload -> inference succeeds!
    let r_unload = http_request(
        addr,
        "POST /v1/models/unload HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Length: 0\r\n\r\n",
    );
    assert!(r_unload.contains("200 OK") && r_unload.contains("\"status\":\"unloaded\""));

    let r_503 = http_request(addr, &req);
    assert!(r_503.contains("503 Service Unavailable") && r_503.contains("model_unloaded"));

    let r_reload = http_request(
        addr,
        "POST /v1/models/reload HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Length: 0\r\n\r\n",
    );
    assert!(r_reload.contains("200 OK") && r_reload.contains("\"status\":\"reloaded\""));

    let r_chat_after_reload = http_request(addr, &req);
    assert!(
        r_chat_after_reload.contains("200 OK") && r_chat_after_reload.contains("chat.completion")
    );

    // 7. GET /metrics
    let r_metrics = http_request(
        addr,
        "GET /metrics HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\n\r\n",
    );
    assert!(
        r_metrics.contains("ns_requests_total")
            && r_metrics.contains("ns_requests_rejected_backpressure")
            && r_metrics.contains("ns_requests_cancelled")
            && r_metrics.contains("ns_model_loaded 1")
            && r_metrics.contains("ns_tokens_generated_total")
    );

    stop.store(true, Ordering::Release);
    handle.join().unwrap();
    let _ = std::fs::remove_file(&wp);
    let _ = std::fs::remove_file(wp.parent().unwrap().join("tokenizer.bin"));
    let _ = std::fs::remove_dir(wp.parent().unwrap());
}
