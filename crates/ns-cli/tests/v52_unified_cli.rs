//! Public ns executable tests. Wire doubles test error paths, never model quality.
//! The default-feature test below also starts the production inference server with
//! a deterministic CPU model, avoiding external downloads and port reservation races.
#[cfg(feature = "server")]
#[path = "fixtures/phase_v.rs"]
mod fixture;

use ns_core::JsonValue;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::process::{Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

fn run(args: &[&str], addr: Option<SocketAddr>, input: &[u8]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_ns"));
    c.args(args)
        .env_remove("NS_API_KEY")
        .env_remove("NS_ADDR")
        .env_remove("NS_UNIX_SOCKET")
        .env_remove("NS_WINDOWS_PIPE")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Some(a) = addr {
        c.env("NS_ADDR", a.to_string());
    }
    let mut p = c.spawn().unwrap();
    let mut pipe = p.stdin.take().unwrap();
    if !input.is_empty() {
        pipe.write_all(input).unwrap()
    }
    drop(pipe);
    p.wait_with_output().unwrap()
}
fn success(out: Output) -> String {
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}
fn failure(out: Output) -> String {
    assert!(!out.status.success());
    assert!(out.stdout.is_empty());
    String::from_utf8(out.stderr).unwrap()
}
fn server(response: String) -> (SocketAddr, thread::JoinHandle<(String, String)>) {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = l.local_addr().unwrap();
    l.set_nonblocking(true).unwrap();
    (
        addr,
        thread::spawn(move || {
            let start = Instant::now();
            let (mut s, _) = loop {
                match l.accept() {
                    Ok(v) => break v,
                    Err(e)
                        if e.kind() == std::io::ErrorKind::WouldBlock
                            && start.elapsed() < Duration::from_secs(8) =>
                    {
                        thread::sleep(Duration::from_millis(5))
                    }
                    Err(e) => panic!("mock accept: {e}"),
                }
            };
            s.set_nonblocking(false).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
            let mut r = BufReader::new(&s);
            let mut path = String::new();
            r.read_line(&mut path).unwrap();
            let mut size = 0;
            loop {
                let mut h = String::new();
                assert_ne!(r.read_line(&mut h).unwrap(), 0);
                if h == "\r\n" {
                    break;
                }
                if let Some(n) = h.strip_prefix("Content-Length: ") {
                    size = n.trim().parse::<usize>().unwrap()
                }
            }
            let mut body = vec![0; size];
            r.read_exact(&mut body).unwrap();
            drop(r);
            s.write_all(response.as_bytes()).unwrap();
            (path.trim_end().to_owned(), String::from_utf8(body).unwrap())
        }),
    )
}
fn json_response(body: &str) -> String {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
}
#[test]
fn pipeline_and_preview_preserve_text_and_extract_daemon_reply() {
    for (cmd, system) in [
        ("ask", "Answer"),
        ("explain", "Explain"),
        ("review", "Review"),
        ("fix", "Preview"),
        ("test", "Suggest tests"),
    ] {
        let (a, t) = server(json_response(
            r#"{"choices":[{"message":{"content":"line1\nline2"}}]}"#,
        ));
        let mut args = vec![cmd, "--model", "tiny", "--max-tokens", "7", "--jsonl"];
        if cmd == "fix" {
            args.push("--preview")
        }
        let out = success(run(&args, Some(a), "foo \"x\"\n🦀\n".as_bytes()));
        assert_eq!(
            JsonValue::parse(out.trim())
                .unwrap()
                .get("text")
                .unwrap()
                .as_str(),
            Some("line1\nline2")
        );
        let (path, body) = t.join().unwrap();
        assert_eq!(path, "POST /v1/chat/completions HTTP/1.1");
        let v = JsonValue::parse(&body).unwrap();
        let messages = v.get("messages").unwrap().as_array().unwrap();
        assert_eq!(messages[0].get("role").unwrap().as_str(), Some("system"));
        assert!(
            messages[0]
                .get("content")
                .unwrap()
                .as_str()
                .unwrap()
                .starts_with(system)
        );
        assert_eq!(
            messages[1].get("content").unwrap().as_str(),
            Some("foo \"x\"\n🦀\n")
        );
        assert_eq!(v.get("model").unwrap().as_str(), Some("tiny"));
        assert_eq!(v.get("max_completion_tokens").unwrap().as_u64(), Some(7));
    }
}
#[test]
fn effort_budgets_are_sent_to_the_native_task_endpoint() {
    for (tier, count) in [("low", 2), ("medium", 4), ("high", 8)] {
        let (a, t) = server(json_response(
            r#"{"text":"selected","candidates_generated":8}"#,
        ));
        assert_eq!(
            success(run(
                &["ask", "--effort", tier, "--max-tokens", "4", "hello"],
                Some(a),
                b""
            ))
            .trim(),
            "selected"
        );
        let (path, body) = t.join().unwrap();
        assert_eq!(path, "POST /v1/tasks HTTP/1.1");
        let j = JsonValue::parse(&body).unwrap();
        let s = &j.get("steps").unwrap().as_array().unwrap()[0];
        assert_eq!(s.get("candidates").unwrap().as_i64(), Some(count));
        assert_eq!(s.get("max_tokens").unwrap().as_i64(), Some(4));
    }
}
#[test]
fn restrictions_fail_before_connecting_or_applying_changes() {
    for (args, msg) in [
        (vec!["ask", "--addr", "192.0.2.1:80", "x"], "loopback"),
        (
            vec!["ask", "--addr", "https://example.invalid", "x"],
            "loopback",
        ),
        (
            vec!["ask", "--effort", "extra-high", "x"],
            "daemon supports",
        ),
        (
            vec!["ask", "--effort", "high", "--max-tokens", "200", "x"],
            "1024",
        ),
        (vec!["fix", "x"], "requires --preview"),
        (vec!["test", "--preview", "x"], "only valid for fix"),
        (vec!["ask", "--session", "../../unsafe", "x"], "session ID"),
        (
            vec!["ask", "--session", "s-1", "--stream", "--json", "x"],
            "streaming supports",
        ),
        (vec!["serve", "model", "--host", "0.0.0.0"], "loopback"),
    ] {
        assert!(
            failure(run(&args, None, b"")).contains(msg),
            "expected {msg}"
        )
    }
    assert!(failure(run(&["explain"], None, &vec![b'a'; 65537])).contains("64 KiB"));
    assert!(failure(run(&["ask"], None, &[255, 254])).contains("UTF-8"));
}
#[test]
fn refused_redirects_oversize_and_incomplete_body_report_errors() {
    for (response, msg) in [
        (
            "HTTP/1.1 302 Found\r\nLocation: http://192.0.2.1\r\nContent-Length: 0\r\n\r\n",
            "302",
        ),
        (
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2097153\r\n\r\n",
            "oversized",
        ),
        (
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 22\r\n\r\n{}",
            "truncated",
        ),
    ] {
        let (a, t) = server(response.to_owned());
        assert!(failure(run(&["status"], Some(a), b"")).contains(msg));
        t.join().unwrap();
    }
}
#[test]
fn streams_native_sse_chunks_as_json_lines_and_requires_done() {
    let event = "data: {\"choices\":[{\"delta\":{\"content\":\"a\\nb\"}}]}\n\n";
    for (done, pass) in [("data: [DONE]\n\n", true), ("", false)] {
        let (a, t) = server(format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n{event}{done}"
        ));
        let out = run(&["ask", "--stream", "--jsonl", "hi"], Some(a), b"");
        if pass {
            let s = success(out);
            assert_eq!(s.lines().count(), 2);
            let mut lines = s.lines();
            assert_eq!(
                JsonValue::parse(lines.next().unwrap())
                    .unwrap()
                    .get("delta")
                    .unwrap()
                    .as_str(),
                Some("a\nb")
            );
            assert_eq!(
                JsonValue::parse(lines.next().unwrap())
                    .unwrap()
                    .get("done")
                    .unwrap()
                    .as_bool(),
                Some(true)
            )
        } else {
            assert!(!out.status.success());
            assert!(String::from_utf8_lossy(&out.stderr).contains("[DONE]"))
        }
        let (_, b) = t.join().unwrap();
        assert_eq!(
            JsonValue::parse(&b)
                .unwrap()
                .get("stream")
                .unwrap()
                .as_bool(),
            Some(true)
        )
    }
}
#[test]
fn config_and_completion_do_not_need_a_daemon() {
    let conf = success(run(&["config", "--addr", "[::1]:8080"], None, b""));
    assert_eq!(
        JsonValue::parse(conf.trim())
            .unwrap()
            .get("addr")
            .unwrap()
            .as_str(),
        Some("[::1]:8080")
    );
    assert!(
        success(run(&["completion", "powershell"], None, b""))
            .contains("Register-ArgumentCompleter")
    );
}
#[test]
fn static_completion_checks_context_without_daemon() {
    let suggest = |prefix: &str, words: &[&str]| {
        let mut args = vec![
            "completion".to_owned(),
            "suggest".to_owned(),
            format!("--prefix={prefix}"),
        ];
        args.extend(words.iter().map(|w| format!("--word={w}")));
        let refs: Vec<_> = args.iter().map(String::as_str).collect();
        success(run(&refs, None, b""))
            .lines()
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    assert_eq!(suggest("h", &["ask", "--effort"]), ["high"]);
    assert_eq!(suggest("", &["ask", "--stream", "--effort"]), ["instant"]);
    assert_eq!(suggest("ex", &["sessions"]), ["export"]);
    assert_eq!(suggest("", &["memory", "init"]), ["--out"]);
    assert_eq!(
        suggest("--pr", &["fix", "literal $() ; & | text"]),
        ["--preview"]
    );
    assert!(suggest("--pr", &["review"]).is_empty());
    assert!(suggest("--", &["ask", "--"]).is_empty());
    assert!(suggest("*", &["ask", "--effort"]).is_empty());
    assert!(suggest("", &["ask", "--model"]).is_empty());
    assert!(
        !suggest("--", &["ask", "--stream", "--model", "alias"])
            .iter()
            .any(|w| matches!(w.as_str(), "--json" | "--session" | "--model" | "--stream"))
    );
}
#[cfg(feature = "server")]
#[test]
fn actual_cpu_daemon_client_generation_and_session_lifecycle() {
    use ns_core::{BackendKind, RuntimeConfig};
    use ns_runtime::Model;
    use ns_server::{InferenceServer, ServerConfig};
    use std::sync::atomic::Ordering;
    let f = fixture::Fixture::new();
    let m = Model::load_with_tokenizer(
        &f.model,
        &f.tokenizer,
        RuntimeConfig {
            backend: BackendKind::CpuScalar,
            num_threads: Some(1),
            ..Default::default()
        },
    )
    .unwrap();
    let srv = InferenceServer::bind(
        m,
        ServerConfig {
            port: 0,
            model_alias: "fixture".into(),
            ..Default::default()
        },
    )
    .unwrap();
    let addr = srv.local_addr();
    let stop = srv.shutdown_handle();
    let thread = thread::spawn(move || srv.serve_forever().unwrap());
    let ask = |args: &[&str]| success(run(args, Some(addr), b""));
    let health = ask(&["status"]);
    assert_eq!(
        JsonValue::parse(&health)
            .unwrap()
            .get("model_loads_total")
            .unwrap()
            .as_u64(),
        Some(1)
    );
    let models = ask(&["models"]);
    assert!(models.contains("fixture"));
    assert_eq!(ask(&["ask", "--max-tokens", "4", "compute"]).trim(), "7");
    let task = JsonValue::parse(&ask(&[
        "ask",
        "--effort",
        "medium",
        "--max-tokens",
        "4",
        "--json",
        "compute",
    ]))
    .unwrap();
    assert_eq!(task.get("candidates_generated").unwrap().as_u64(), Some(4));
    let created = JsonValue::parse(&ask(&["sessions", "create"])).unwrap();
    let id = created.get("id").unwrap().as_str().unwrap();
    assert!(ask(&["sessions"]).contains(id));
    let turn = JsonValue::parse(&ask(&[
        "ask",
        "--session",
        id,
        "--max-tokens",
        "4",
        "--json",
        "compute",
    ]))
    .unwrap();
    assert_eq!(turn.get("turns").unwrap().as_u64(), Some(1));
    assert_eq!(turn.get("text").unwrap().as_str(), Some("7"));
    let named = ask(&[
        "ask",
        "--session",
        id,
        "--stream",
        "--jsonl",
        "--max-tokens",
        "4",
        "compute",
    ]);
    let frames: Vec<_> = named
        .lines()
        .map(|l| JsonValue::parse(l).unwrap())
        .collect();
    let text: String = frames
        .iter()
        .filter_map(|v| v.get("delta").and_then(JsonValue::as_str))
        .collect();
    assert_eq!(text, "7");
    let committed = frames.iter().find_map(|v| v.get("result")).unwrap();
    assert_eq!(committed.get("turns").unwrap().as_u64(), Some(2));
    assert_eq!(committed.get("text").unwrap().as_str(), Some("7"));
    assert_eq!(
        frames.last().unwrap().get("done").unwrap().as_bool(),
        Some(true)
    );
    let cancel = JsonValue::parse(&ask(&["sessions", "cancel", id])).unwrap();
    assert_eq!(cancel.get("cancelled").unwrap().as_bool(), Some(false));
    let snapshot = ask(&["sessions", "export", id]);
    assert_eq!(
        JsonValue::parse(&snapshot)
            .unwrap()
            .get("turns")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert!(ask(&["sessions", "close", id]).contains("true"));
    let imported = JsonValue::parse(&success(run(
        &["sessions", "restore"],
        Some(addr),
        snapshot.as_bytes(),
    )))
    .unwrap();
    let restored_id = imported.get("id").unwrap().as_str().unwrap();
    assert_ne!(restored_id, id);
    let next = JsonValue::parse(&ask(&[
        "ask",
        "--session",
        restored_id,
        "--max-tokens",
        "4",
        "--json",
        "compute",
    ]))
    .unwrap();
    assert_eq!(next.get("turns").unwrap().as_u64(), Some(3));
    assert!(ask(&["sessions", "close", restored_id]).contains("true"));
    let h = JsonValue::parse(&ask(&["status"])).unwrap();
    assert_eq!(h.get("model_loads_total").unwrap().as_u64(), Some(1));
    stop.store(true, Ordering::Release);
    thread.join().unwrap()
}

#[test]
fn pipe_config_refuses_remote_names_and_ambiguous_transports() {
    let run = |pipe: &str, address: Option<&str>, socket: Option<&str>| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_ns"));
        c.arg("config")
            .env_remove("NS_ADDR")
            .env_remove("NS_UNIX_SOCKET")
            .env("NS_WINDOWS_PIPE", pipe);
        if let Some(address) = address {
            c.env("NS_ADDR", address);
        }
        if let Some(socket) = socket {
            c.env("NS_UNIX_SOCKET", socket);
        }
        c.output().unwrap()
    };
    for name in ["", ".", "..", "remote/name", "..\\remote", "a b", "a:1"] {
        assert!(!run(name, None, None).status.success());
    }
    assert!(
        !run("ns-local", Some("127.0.0.1:8080"), None)
            .status
            .success()
    );
    assert!(!run("ns-local", None, Some("/tmp/socket")).status.success());
    let valid = run("ns-local", None, None);
    #[cfg(windows)]
    {
        let json = JsonValue::parse(success(valid).trim()).unwrap();
        assert_eq!(json.get("windows_pipe").unwrap().as_str(), Some("ns-local"));
        assert_eq!(json.get("addr"), Some(&JsonValue::Null));
    }
    #[cfg(not(windows))]
    assert!(failure(valid).contains("not supported"));
}
