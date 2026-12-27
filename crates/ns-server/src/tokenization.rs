//! Native tokenizer-only local routes. The already-loaded immutable model
//! owns the tokenizer; no inference session, KV allocation or second model.
use super::{
    LoadedSlot, ModelManagerState, ServerConfig, write_error_response, write_json_response,
};
use ns_core::{JsonValue, json_escape};
use ns_runtime::Model;
use std::fmt::Write as _;
use std::net::TcpStream;
use std::sync::Arc;

const BODY: usize = 128 * 1024;
const TEXT: usize = 16 * 1024;
const IDS: usize = 4096;
const DECODED: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    Invalid,
    Limit,
    Alias,
    Unloaded,
    Nonlocal,
    Inconsistent,
}

impl Failure {
    fn send(self, stream: &mut TcpStream) -> Result<(), ()> {
        let (status, reason, code, message) = match self {
            Self::Invalid => (
                400,
                "Bad Request",
                "invalid_tokenizer_request",
                "invalid tokenizer request fields or token IDs",
            ),
            Self::Limit => (
                400,
                "Bad Request",
                "tokenizer_limit",
                "tokenizer request or response exceeds configured bounds",
            ),
            Self::Alias => (
                404,
                "Not Found",
                "model_not_found",
                "unknown configured model alias",
            ),
            Self::Unloaded => (
                503,
                "Service Unavailable",
                "model_unloaded",
                "no ready resident tokenizer",
            ),
            Self::Nonlocal => (
                403,
                "Forbidden",
                "local_only",
                "tokenizer routes require a loopback listener and peer",
            ),
            Self::Inconsistent => (
                500,
                "Internal Server Error",
                "tokenizer_inconsistent",
                "resident tokenizer emitted an out-of-range token",
            ),
        };
        let kind = if status >= 500 {
            "server_error"
        } else {
            "invalid_request_error"
        };
        let _ = write_error_response(stream, status, reason, message, kind, code);
        Err(())
    }
}

enum Request {
    Encode(String),
    Decode { ids: Vec<u32>, skip_special: bool },
}

fn parse(path: &str, body: &str, alias: &str) -> Result<Request, Failure> {
    if body.len() > BODY {
        return Err(Failure::Limit);
    }
    let json = JsonValue::parse_integral_unique(body).map_err(|_| Failure::Invalid)?;
    let fields = if path == "/v1/tokenize" {
        &["model", "text"][..]
    } else {
        &["model", "ids", "skip_special"][..]
    };
    if !json
        .as_object()
        .is_some_and(|o| o.keys().all(|k| fields.contains(&k.as_str())))
    {
        return Err(Failure::Invalid);
    }
    if let Some(model) = json.get("model") {
        let model = model
            .as_str()
            .filter(|s| !s.trim().is_empty() && s.len() <= 1024)
            .ok_or(Failure::Invalid)?;
        if model != alias {
            return Err(Failure::Alias);
        }
    }
    if path == "/v1/tokenize" {
        let text = json
            .get("text")
            .and_then(JsonValue::as_str)
            .filter(|s| !s.is_empty())
            .ok_or(Failure::Invalid)?;
        if text.len() > TEXT {
            return Err(Failure::Limit);
        }
        return Ok(Request::Encode(text.to_owned()));
    }
    if path != "/v1/detokenize" {
        return Err(Failure::Invalid);
    }
    let words = json
        .get("ids")
        .and_then(JsonValue::as_array)
        .filter(|a| !a.is_empty())
        .ok_or(Failure::Invalid)?;
    if words.len() > IDS {
        return Err(Failure::Limit);
    }
    let mut ids = Vec::with_capacity(words.len());
    for word in words {
        let JsonValue::Int(token) = word else {
            return Err(Failure::Invalid);
        };
        ids.push(u32::try_from(*token).map_err(|_| Failure::Invalid)?);
    }
    let skip_special = json
        .get("skip_special")
        .map_or(Ok(false), |v| v.as_bool().ok_or(Failure::Invalid))?;
    Ok(Request::Decode { ids, skip_special })
}

// Holds only a read reference to the current residency. Explicit model unload
// can transition to Draining, but the old slot remains alive until this
// bounded operation finishes. No session admission counter is incremented.
struct TokenizerUse<'a> {
    slot: Option<Arc<LoadedSlot>>,
    manager: &'a ModelManagerState,
}

impl Drop for TokenizerUse<'_> {
    fn drop(&mut self) {
        drop(self.slot.take());
        self.manager.finish_use();
    }
}

fn perform(model: &Model, request: Request, alias: &str) -> Result<String, Failure> {
    let tokenizer = model.tokenizer();
    // Both the tokenizer's addressable range and the model execution vocab
    // must admit an ID. Native sparse/empty token semantics remain unchanged
    // for slots inside this range (the tokenizer is the source of truth).
    let vocab = tokenizer.vocab_size().min(model.config().vocab_size);
    let valid = |id: u32| usize::try_from(id).is_ok_and(|n| n < vocab);
    let alias = json_escape(alias);
    match request {
        Request::Encode(text) => {
            let ids = tokenizer.encode(&text);
            if ids.len() > IDS {
                return Err(Failure::Limit);
            }
            if !ids.iter().copied().all(valid) {
                return Err(Failure::Inconsistent);
            }
            let count = ids.len();
            let mut value =
                format!(r#"{{"object":"ns.tokens","model":"{alias}","count":{count},"ids":["#);
            for (i, id) in ids.iter().enumerate() {
                if i != 0 {
                    value.push(',');
                }
                let _ = write!(value, "{id}");
            }
            value.push_str("]}");
            Ok(value)
        }
        Request::Decode { ids, skip_special } => {
            if !ids.iter().copied().all(valid) {
                return Err(Failure::Invalid);
            }
            // Current native tokenizer decoders concatenate these exact raw
            // pieces, then do lossy UTF-8 conversion and possible prefix
            // normalization. Refuse oversized raw concatenation before the
            // decoder allocates; lossy expansion is at most 3x this bound,
            // and the final text is independently capped before JSON output.
            ids.iter().try_fold(0usize, |total, id| {
                total
                    .checked_add(tokenizer.decode_token_bytes(*id, skip_special).len())
                    .filter(|n| *n <= DECODED)
                    .ok_or(Failure::Limit)
            })?;
            let text = tokenizer.decode(&ids, skip_special);
            if text.len() > DECODED {
                return Err(Failure::Limit);
            }
            Ok(format!(
                r#"{{"object":"ns.text","model":"{alias}","count":{},"text":"{}"}}"#,
                ids.len(),
                json_escape(&text)
            ))
        }
    }
}

pub(super) fn route(
    stream: &mut TcpStream,
    state: &ModelManagerState,
    cfg: &ServerConfig,
    path: &str,
    body: &str,
) -> Result<(), ()> {
    // Host, Origin and configured Bearer authentication already run in the
    // shared HTTP parser. Additionally limit these native routes to local
    // listeners and peers; never open a checkpoint path supplied by a caller.
    if !matches!(
        cfg.host.as_str(),
        "127.0.0.1" | "localhost" | "::1" | "[::1]"
    ) || !stream.local_addr().is_ok_and(|a| a.ip().is_loopback())
        || !stream.peer_addr().is_ok_and(|a| a.ip().is_loopback())
    {
        return Failure::Nonlocal.send(stream);
    }
    let request = match parse(path, body, &cfg.model_alias) {
        Ok(request) => request,
        Err(e) => return e.send(stream),
    };
    let Some(slot) = state.current() else {
        return Failure::Unloaded.send(stream);
    };
    let resident = TokenizerUse {
        slot: Some(slot),
        manager: state,
    };
    let result = perform(
        &resident.slot.as_ref().expect("resident tokenizer").model,
        request,
        &cfg.model_alias,
    );
    // Let unload/eviction reap weights before possibly slow response writes.
    drop(resident);
    match result {
        Ok(value) => write_json_response(stream, 200, "OK", &value).map_err(|_| ()),
        Err(e) => e.send(stream),
    }
}
