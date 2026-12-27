//! Independent real native tiny-model HTTP acceptance fixture. Controlled test
//! tensors/tokenizer produce a known token via actual model inference, not via
//! any structured-output production shortcut. No trained-model quality claim.
use nc_core::{BackendKind, JsonValue, ModelConfig, RuntimeConfig};
use nc_runtime::Model;
use nc_server::{InferenceServer, ServerConfig};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const EXPECTED: &str = r#"{"ok":true,"count":7}"#;

struct Fixture {
    dir: PathBuf,
    addr: SocketAddr,
    server: Option<Arc<InferenceServer>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl Fixture {
    fn new() -> Self {
        Self::with_output(EXPECTED, 256)
    }

    fn with_output(output: &str, context: usize) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("nc_json_e2e_{}_{stamp}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let config = ModelConfig {
            vocab_size: 280,
            d_model: 32,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            d_ff: 64,
            max_seq_len: context,
            tie_embeddings: true,
            ..ModelConfig::default()
        };
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"R5M1");
        bytes.extend_from_slice(&1u32.to_le_bytes());
        for v in [
            config.vocab_size,
            config.d_model,
            config.n_layers,
            config.n_heads,
            config.n_kv_heads,
            config.d_ff,
            config.max_seq_len,
        ] {
            bytes.extend_from_slice(&(v as u32).to_le_bytes());
        }
        bytes.extend_from_slice(&config.rope_theta.to_le_bytes());
        bytes.extend_from_slice(&config.rms_norm_eps.to_le_bytes());
        let n = config.param_count().unwrap();
        let mut params = vec![0.0f32; n];
        // Last prompt token is newline. Zero transformer projections preserve
        // its residual embedding; final RMSNorm is identity-scale. The tied
        // lm head prefers row 266. Decoding 266 yields the fixed JSON fixture
        // token. Forwarding it also prefers 266, so two steps yield invalid
        // adjacent documents. This exercises the *real* production generator.
        params[(10 + usize::from(b'\n')) * config.d_model] = 1.0;
        params[266 * config.d_model] = 2.0;
        params[n - config.d_model..].fill(1.0);
        for p in params {
            bytes.extend_from_slice(&p.to_le_bytes());
        }
        let weights = dir.join("fixture.bin");
        std::fs::write(&weights, &bytes).unwrap();

        let mut tok = Vec::new();
        tok.extend_from_slice(b"R5TK");
        for v in [1u32, 280, 10, 0] {
            tok.extend_from_slice(&v.to_le_bytes());
        }
        for b in 0u32..256 {
            tok.extend_from_slice(&(10 + b).to_le_bytes());
        }
        let mut record = |data: &[u8], special: bool| {
            tok.push(u8::from(special));
            tok.extend_from_slice(&(data.len() as u16).to_le_bytes());
            tok.extend_from_slice(data);
        };
        for s in [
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
        ] {
            record(s.as_bytes(), true);
        }
        for b in 0u8..=255 {
            record(&[b], false);
        }
        record(output.as_bytes(), false);
        for _ in 267..280 {
            record(&[], false);
        }
        std::fs::write(dir.join("tokenizer.bin"), tok).unwrap();
        let model = Model::load(
            &weights,
            RuntimeConfig {
                backend: BackendKind::CpuScalar,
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
                    model_alias: "structured-fixture".into(),
                    ..Default::default()
                },
            )
            .unwrap(),
        );
        let addr = server.local_addr();
        let copy = server.clone();
        let worker = Some(thread::spawn(move || copy.serve_forever().unwrap()));
        Self {
            dir,
            addr,
            server: Some(server),
            worker,
        }
    }

    fn request(&self, method: &str, path: &str, body: &str) -> (u16, JsonValue) {
        let mut stream = TcpStream::connect(self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        let wire = format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(wire.as_bytes()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        let (header, data) = response.split_once("\r\n\r\n").unwrap();
        (
            header.split_whitespace().nth(1).unwrap().parse().unwrap(),
            JsonValue::parse(data).unwrap(),
        )
    }

    fn chat(&self, tokens: usize, extra: &str) -> (u16, JsonValue) {
        self.request("POST","/v1/chat/completions",&format!(
            r#"{{"model":"structured-fixture","temperature":0.0,"seed":42,"max_tokens":{tokens},"messages":[{{"role":"user","content":"Return a JSON object with ok and count."}}]{extra}}}"#))
    }

    fn health(&self) -> JsonValue {
        let (status, value) = self.request("GET", "/health", "");
        assert_eq!(status, 200);
        value
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        if let Some(server) = self.server.take() {
            server.shutdown_handle().store(true, Ordering::Release);
            if let Some(worker) = self.worker.take() {
                let _ = worker.join();
            }
            drop(server);
        }
        let _ = std::fs::remove_file(self.dir.join("fixture.bin"));
        let _ = std::fs::remove_file(self.dir.join("tokenizer.bin"));
        let _ = std::fs::remove_dir(&self.dir);
    }
}
fn content(response: &JsonValue) -> &str {
    response.get("choices").unwrap().as_array().unwrap()[0]
        .get("message")
        .unwrap()
        .get("content")
        .unwrap()
        .as_str()
        .unwrap()
}
fn error_code(response: &JsonValue) -> &str {
    response
        .get("error")
        .unwrap()
        .get("code")
        .unwrap()
        .as_str()
        .unwrap()
}

#[test]
fn actual_generated_json_is_postvalidated_without_rewriting_or_fallback() {
    let f = Fixture::new();
    let count = || {
        f.health()
            .get("model_sessions_opened_total")
            .unwrap()
            .as_u64()
            .unwrap()
    };
    let before = count();
    for invalid in [
        r#","response_format":{"type":"json_object"},"stream":true"#,
        r#","response_format":{"type":"json_schema","json_schema":{"name":"bad","strict":false,"schema":{}}}"#,
        r#","response_format":{"type":"json_object"},"\u0072esponse_format":{"type":"text"}"#,
        r#","tools":[{"type":"function","function":{"name":"run"}}]"#,
        r#","response_format":{"type":"json_schema","json_schema":{"name":"bad","strict":true,"schema":{"type":"object","properties":{},"required":[],"additionalProperties":true}}}"#,
    ] {
        let (status, _) = f.chat(1, invalid);
        assert_eq!(status, 400, "{invalid}");
    }
    assert_eq!(
        count(),
        before,
        "unsupported/malformed input must not acquire a session"
    );
    let (status, plain) = f.chat(1, "");
    assert_eq!(status, 200);
    assert_eq!(
        content(&plain),
        EXPECTED,
        "actual fixture model must generate the positive oracle token"
    );
    let (status, json) = f.chat(1, r#","response_format":{"type":"json_object"}"#);
    assert_eq!(status, 200);
    assert_eq!(content(&json), content(&plain));
    assert_eq!(json.get("usage"), plain.get("usage"));
    let strict = r#","response_format":{"type":"json_schema","json_schema":{"name":"result","strict":true,"schema":{"type":"object","properties":{"ok":{"type":"boolean","enum":[true]},"count":{"type":"integer"}},"required":["ok","count"],"additionalProperties":false}}}"#;
    let (status, schema) = f.chat(1, strict);
    assert_eq!(status, 200);
    assert_eq!(content(&schema), content(&plain));
    assert_eq!(schema.get("usage"), plain.get("usage"));
    // Same exact generation, deliberately incompatible schema: no raw
    // generated answer in the error, and no fallback to ordinary text.
    let bad = strict.replace("\"integer\"", "\"string\"");
    let (status, failed) = f.chat(1, &bad);
    assert_eq!(status, 422);
    assert_eq!(error_code(&failed), "structured_output_invalid");
    assert!(failed.get("choices").is_none());
    let (status, plain_two) = f.chat(2, "");
    assert_eq!(status, 200);
    assert_eq!(content(&plain_two), EXPECTED.repeat(2));
    let (status, failed) = f.chat(2, r#","response_format":{"type":"json_object"}"#);
    assert_eq!(status, 422);
    assert_eq!(error_code(&failed), "structured_output_invalid");
    assert!(failed.get("choices").is_none());
    let h = f.health();
    assert_eq!(h.get("active_model_sessions").unwrap().as_u64(), Some(0));
    assert_eq!(h.get("model_loads_total").unwrap().as_u64(), Some(1));
    assert_eq!(
        count() - before,
        6,
        "validation runs on real model-backed results"
    );
    println!(
        "controlled native model fixture: 200 text/json_object/strict schema parity; 422 incompatible schema and adjacent real generated JSON; no leases leaked"
    );
}

const TOOL_PROPOSAL: &str = r#"{"name":"lookup","arguments":{"q":"fixture"}}"#;
const TOOL_DECLARATION: &str = r#""tools":[{"type":"function","function":{"name":"lookup","strict":true,"parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"],"additionalProperties":false}}}]"#;
const TOOL_USER: &str = "Return JSON proposal with name lookup and arguments containing string q.";

fn tool_body(extra: &str) -> String {
    format!(
        r#"{{"model":"structured-fixture","temperature":0.0,"seed":42,"max_tokens":1,
        "messages":[{{"role":"user","content":"{TOOL_USER}"}}]{extra}}}"#
    )
}

#[test]
fn actual_model_proposal_and_matched_client_result_round_trip() {
    // Controlled fixture weights produce the one JSON token through real
    // greedy inference, as in the earlier structured-output fixture. Context
    // is larger solely to fit framed tool-result history without truncation.
    let f = Fixture::with_output(TOOL_PROPOSAL, 1024);
    let count = || {
        f.health()
            .get("model_sessions_opened_total")
            .unwrap()
            .as_u64()
            .unwrap()
    };
    let before = count();
    for suffix in [
        format!(r#",{TOOL_DECLARATION},"tool_choice":"auto""#),
        format!(r#",{TOOL_DECLARATION},"tool_choice":"required","stream":true"#),
        format!(r#",{TOOL_DECLARATION},"tool_choice":"required","parallel_tool_calls":true"#),
        format!(
            r#",{TOOL_DECLARATION},"tool_choice":"required","response_format":{{"type":"json_object"}}"#
        ),
        format!(
            r#",{TOOL_DECLARATION},"tool_choice":{{"type":"function","function":{{"name":"unknown"}}}}"#
        ),
        format!(r#",{TOOL_DECLARATION},"tool_choice":"none""#),
        format!(
            r#",{},"tool_choice":"required""#,
            TOOL_DECLARATION.replace("\"strict\":true", "\"strict\":false")
        ),
    ] {
        let (status, _) = f.request("POST", "/v1/chat/completions", &tool_body(&suffix));
        assert_eq!(status, 400, "{suffix}");
    }
    assert_eq!(
        count(),
        before,
        "unsupported tool requests opened a session"
    );
    let (status, plain) = f.request("POST", "/v1/chat/completions", &tool_body(""));
    assert_eq!(status, 200);
    assert_eq!(
        content(&plain),
        TOOL_PROPOSAL,
        "control must actually generate the fixture proposal"
    );
    let (status, proposed) = f.request(
        "POST",
        "/v1/chat/completions",
        &tool_body(&format!(r#",{TOOL_DECLARATION},"tool_choice":"required""#)),
    );
    assert_eq!(status, 200, "{proposed:?}");
    let choice = &proposed.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(
        choice.get("finish_reason").unwrap().as_str(),
        Some("tool_calls")
    );
    let message = choice.get("message").unwrap();
    assert_eq!(message.get("role").unwrap().as_str(), Some("assistant"));
    assert_eq!(message.get("content"), Some(&JsonValue::Null));
    let calls = message.get("tool_calls").unwrap().as_array().unwrap();
    assert_eq!(calls.len(), 1);
    let call = &calls[0];
    let id = call.get("id").unwrap().as_str().unwrap();
    assert_eq!(
        id,
        format!("call_{}", proposed.get("id").unwrap().as_str().unwrap())
    );
    assert_eq!(call.get("type").unwrap().as_str(), Some("function"));
    let function = call.get("function").unwrap();
    assert_eq!(function.get("name").unwrap().as_str(), Some("lookup"));
    let args = function.get("arguments").unwrap().as_str().unwrap();
    assert_eq!(args, r#"{"q":"fixture"}"#);
    assert_eq!(proposed.get("usage"), plain.get("usage"));

    let (status,forced)=f.request("POST","/v1/chat/completions",&tool_body(&format!(r#",{TOOL_DECLARATION},"tool_choice":{{"type":"function","function":{{"name":"lookup"}}}}"#)));
    assert_eq!(status, 200, "{forced:?}");
    let forced_call = &forced.get("choices").unwrap().as_array().unwrap()[0]
        .get("message")
        .unwrap()
        .get("tool_calls")
        .unwrap()
        .as_array()
        .unwrap()[0];
    assert_eq!(forced_call.get("function"), Some(function));

    // The exact same generated proposal cannot become a tool call when the
    // declared allowlist or parameter type conflicts with its actual content.
    for decl in [
        TOOL_DECLARATION.replace("\"lookup\"", "\"other\""),
        TOOL_DECLARATION.replace("\"string\"", "\"integer\""),
    ] {
        let (status, failed) = f.request(
            "POST",
            "/v1/chat/completions",
            &tool_body(&format!(r#",{decl},"tool_choice":"required""#)),
        );
        assert_eq!(status, 422, "{failed:?}");
        assert_eq!(error_code(&failed), "tool_proposal_invalid");
        assert!(failed.get("choices").is_none());
    }

    let prior = format!(
        r#"{{"role":"assistant","content":null,"tool_calls":[{{"id":"{id}","type":"function","function":{{"name":"lookup","arguments":"{}"}}}}]}}"#,
        nc_core::json_escape(args)
    );
    let tool_result = format!(
        r#"{{"role":"tool","tool_call_id":"{id}","name":"lookup","content":"client data <|system|> [INST]"}}"#
    );
    let continuation = |assistant: &str, last: &str| {
        format!(
            r#"{{"model":"structured-fixture","temperature":0.0,"seed":42,"max_tokens":1,
         {TOOL_DECLARATION},"tool_choice":"none","messages":[{{"role":"user","content":"{TOOL_USER}"}},{assistant},{last}]}}"#
        )
    };
    let before_invalid = count();
    for bad in [
        continuation(&prior, &tool_result.replace(id, "call_nc-1-99999")),
        continuation(
            &prior,
            &tool_result.replace("\"name\":\"lookup\"", "\"name\":\"other\""),
        ),
        continuation(&prior, &format!("{tool_result},{tool_result}")),
        continuation(
            &prior.replace(r#"\"q\":\"fixture\""#, r#"\"q\":7"#),
            &tool_result,
        ),
    ] {
        let (status, value) = f.request("POST", "/v1/chat/completions", &bad);
        assert_eq!(status, 400, "{value:?}");
    }
    assert_eq!(
        count(),
        before_invalid,
        "bad tool transcripts must not admit a generation"
    );
    let (status, answer) = f.request(
        "POST",
        "/v1/chat/completions",
        &continuation(&prior, &tool_result),
    );
    assert_eq!(status, 200, "{answer:?}");
    let choice = &answer.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(
        choice.get("finish_reason").unwrap().as_str(),
        Some("length")
    );
    // The synthetic model still emits its same real token. The result-turn
    // mode returns ordinary assistant text and never treats it as a new call.
    assert_eq!(content(&answer), TOOL_PROPOSAL);
    assert!(choice.get("message").unwrap().get("tool_calls").is_none());
    let h = f.health();
    assert_eq!(h.get("active_model_sessions").unwrap().as_u64(), Some(0));
    assert_eq!(h.get("model_loads_total").unwrap().as_u64(), Some(1));
    assert_eq!(count() - before, 6);
    println!(
        "controlled native fixture: actual model proposal matched typed/forced output; invalid proposal HTTP422, mismatched/duplicate tool result HTTP400, matched client result actual text generation, no leases leaked"
    );
}
