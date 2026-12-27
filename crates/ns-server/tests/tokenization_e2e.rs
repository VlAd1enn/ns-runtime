//! Real HTTP tokenizer routes backed by the already-resident native model.
use ns_core::{BackendKind, JsonValue, RuntimeConfig, json_escape};
use ns_runtime::Model;
use ns_server::{InferenceServer, ServerConfig};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
mod common;
use common::{create_tiny_model, http_request};

struct Daemon {
    path: PathBuf,
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}
impl Drop for Daemon {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let _ = std::fs::remove_file(&self.path);
        let _ = std::fs::remove_file(self.path.with_file_name("tokenizer.bin"));
        let _ = std::fs::remove_dir(self.path.parent().unwrap());
    }
}
impl Daemon {
    fn json(&self, method: &str, path: &str, body: &str, status: u16) -> JsonValue {
        let raw = http_request(
            self.addr,
            &format!(
                "{method} {path} HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok-fixture-key\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            ),
        );
        let (header, data) = raw.split_once("\r\n\r\n").unwrap();
        assert_eq!(
            header
                .split_ascii_whitespace()
                .nth(1)
                .unwrap()
                .parse::<u16>()
                .unwrap(),
            status,
            "{path}: {data}"
        );
        JsonValue::parse(data).unwrap()
    }
}
fn token_ids(value: &JsonValue) -> Vec<u32> {
    value
        .get("ids")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|j| {
            let JsonValue::Int(n) = j else {
                panic!("noninteger ID");
            };
            u32::try_from(*n).unwrap()
        })
        .collect()
}
fn ids_json(ids: &[u32]) -> String {
    format!(
        "[{}]",
        ids.iter().map(u32::to_string).collect::<Vec<_>>().join(",")
    )
}
fn number(j: &JsonValue, key: &str) -> i64 {
    let JsonValue::Int(value) = j.get(key).unwrap() else {
        panic!("noninteger counter");
    };
    *value
}

#[test]
fn actual_native_tokenizer_parity_while_only_session_is_pinned() {
    let path = create_tiny_model("tokenization_http");
    let model = Model::load(
        &path,
        RuntimeConfig {
            backend: BackendKind::CpuScalar,
            num_threads: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let input = " Rust α 😀\n\t<|bos|>! ";
    let expected = model.tokenizer().encode(input);
    let native_all = model.tokenizer().decode(&expected, false);
    let native_skip = model.tokenizer().decode(&expected, true);
    // Same Model is moved into the server; tokenizer oracle uses no second
    // model instance, fixture generation or copied production checkpoint.
    let server = InferenceServer::bind(
        model,
        ServerConfig {
            port: 0,
            model_alias: "token-fixture".into(),
            max_model_sessions: 1,
            api_key: Some("tok-fixture-key".into()),
            ..Default::default()
        },
    )
    .unwrap();
    let addr = server.local_addr();
    let stop = server.shutdown_handle();
    let worker = thread::spawn(move || server.serve_forever().unwrap());
    let d = Daemon {
        path,
        addr,
        stop,
        worker: Some(worker),
    };
    let pinned = d.json("POST", "/v1/sessions", "{}", 201);
    let sid = pinned.get("id").unwrap().as_str().unwrap();
    let before = d.json("GET", "/health", "", 200);
    assert_eq!(number(&before, "active_model_sessions"), 1);
    assert_eq!(number(&before, "model_loads_total"), 1);
    assert_eq!(number(&before, "model_sessions_opened_total"), 1);
    let body = format!(
        r#"{{"model":"token-fixture","text":"{}"}}"#,
        json_escape(input)
    );
    let encoded = d.json("POST", "/v1/tokenize", &body, 200);
    assert_eq!(encoded.get("object").unwrap().as_str(), Some("ns.tokens"));
    assert_eq!(
        encoded.get("model").unwrap().as_str(),
        Some("token-fixture")
    );
    assert_eq!(number(&encoded, "count"), expected.len() as i64);
    assert_eq!(token_ids(&encoded), expected);
    for (skip, native) in [(false, &native_all), (true, &native_skip)] {
        let body = format!(r#"{{"ids":{},"skip_special":{skip}}}"#, ids_json(&expected));
        let decoded = d.json("POST", "/v1/detokenize", &body, 200);
        assert_eq!(decoded.get("object").unwrap().as_str(), Some("ns.text"));
        assert_eq!(
            decoded.get("model").unwrap().as_str(),
            Some("token-fixture")
        );
        assert_eq!(number(&decoded, "count"), expected.len() as i64);
        assert_eq!(decoded.get("text").unwrap().as_str(), Some(native.as_str()));
    }
    // The local API must not synthesize a model/session lease even when the
    // existing session cap is entirely occupied.
    let after = d.json("GET", "/health", "", 200);
    for field in [
        "active_model_sessions",
        "model_loads_total",
        "model_sessions_opened_total",
    ] {
        assert_eq!(number(&before, field), number(&after, field));
    }
    let unauthorized = http_request(
        addr,
        "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nContent-Length: 2\r\n\r\n{}",
    );
    assert!(unauthorized.starts_with("HTTP/1.1 401"));
    let bad_origin = http_request(
        addr,
        "POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer tok-fixture-key\r\nOrigin: https://untrusted.invalid\r\nContent-Length: 2\r\n\r\n{}",
    );
    assert!(bad_origin.starts_with("HTTP/1.1 403"));
    for (path, body, status, code) in [
        (
            "/v1/tokenize",
            r#"{"text":"a","text":"b"}"#,
            400,
            "invalid_tokenizer_request",
        ),
        (
            "/v1/tokenize",
            r#"{"text":"a","unknown":true}"#,
            400,
            "invalid_tokenizer_request",
        ),
        (
            "/v1/tokenize",
            r#"{"text":"a","model":"wrong"}"#,
            404,
            "model_not_found",
        ),
        (
            "/v1/tokenize",
            r#"{"text":""}"#,
            400,
            "invalid_tokenizer_request",
        ),
        (
            "/v1/detokenize",
            r#"{"ids":[0.0]}"#,
            400,
            "invalid_tokenizer_request",
        ),
        (
            "/v1/detokenize",
            r#"{"ids":[-1]}"#,
            400,
            "invalid_tokenizer_request",
        ),
        (
            "/v1/detokenize",
            r#"{"ids":[4294967296]}"#,
            400,
            "invalid_tokenizer_request",
        ),
        (
            "/v1/detokenize",
            r#"{"ids":[280]}"#,
            400,
            "invalid_tokenizer_request",
        ),
        (
            "/v1/detokenize",
            r#"{"ids":[]}"#,
            400,
            "invalid_tokenizer_request",
        ),
        (
            "/v1/detokenize",
            r#"{"ids":[0],"skip_special":1}"#,
            400,
            "invalid_tokenizer_request",
        ),
    ] {
        let e = d.json("POST", path, body, status);
        assert_eq!(
            e.get("error").unwrap().get("code").unwrap().as_str(),
            Some(code)
        );
    }
    let text = format!(r#"{{"text":"{}"}}"#, "x".repeat(16 * 1024 + 1));
    assert_eq!(
        d.json("POST", "/v1/tokenize", &text, 400)
            .get("error")
            .unwrap()
            .get("code")
            .unwrap()
            .as_str(),
        Some("tokenizer_limit")
    );
    let too_many_encoded = format!(r#"{{"text":"{}"}}"#, "x".repeat(4097));
    assert_eq!(
        d.json("POST", "/v1/tokenize", &too_many_encoded, 400)
            .get("error")
            .unwrap()
            .get("code")
            .unwrap()
            .as_str(),
        Some("tokenizer_limit")
    );
    let ids = format!(r#"{{"ids":{}}}"#, ids_json(&vec![10; 4097]));
    assert_eq!(
        d.json("POST", "/v1/detokenize", &ids, 400)
            .get("error")
            .unwrap()
            .get("code")
            .unwrap()
            .as_str(),
        Some("tokenizer_limit")
    );
    let _ = d.json("DELETE", &format!("/v1/sessions/{sid}"), "", 200);
    let _ = d.json("POST", "/v1/models/unload", "{}", 200);
    let e = d.json("POST", "/v1/tokenize", r#"{"text":"a"}"#, 503);
    assert_eq!(
        e.get("error").unwrap().get("code").unwrap().as_str(),
        Some("model_unloaded")
    );
}
