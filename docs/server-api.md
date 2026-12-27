# NS Server 2.0 — HTTP & SSE Inference API (`docs/server-api.md`)

`crates/ns-server` implements a pure-Rust, zero-external-dependency OpenAI-compatible HTTP/1.1 & Server-Sent Events (SSE) inference server.

## Security & Privacy Defaults
- **Loopback-only by default:** Binds strictly to `127.0.0.1:8080`.
- **Mandatory auth for network bind:** Binding to `0.0.0.0` or any non-loopback address is **rejected** unless `--api-key <key>` is supplied (`Authorization: Bearer <key>` enforced on all endpoints except `/health` and `/version`).
- **Zero telemetry & zero prompt logging:** Private prompt and completion payloads are never written to logs or disk.
- **Strict session isolation:** KV-cache and prior conversation state are wiped before every HTTP request.

## Launching the Server
```powershell
nsr serve models_cache/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf --backend cuda --port 8080 --alias qwen2.5-0.5b --max-conns 32 --max-queued 8
```

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Live status (`ok` / `unloaded`), active & queued requests, RSS & VRAM bytes. |
| `GET` | `/version` | Runtime version, API version, target architecture & OS. |
| `GET` | `/v1/models` | OpenAI model list (`id`, `architecture`, `format`, `params`, `dtype`, `context_length`, `backend`, `gpu_layers`). |
| `GET` | `/v1/models/{id}` | Single model descriptor or `404` structured OpenAI error (`model_not_found`). |
| `POST` | `/v1/models/unload` | Unloads active model & session from RAM/VRAM cleanly (inference returns `503 model_unloaded`). |
| `POST` | `/v1/models/reload` | Reloads model from configured path & runtime settings. |
| `POST` | `/v1/completions` | Raw text completion (JSON or `stream: true` SSE) with `usage` & `ns_stats`. |
| `POST` | `/v1/chat/completions` | Multi-turn OpenAI chat completions (JSON or `stream: true` SSE), supports `temperature`, `top_k`, `top_p`, `min_p`, `repetition_penalty`, `frequency_penalty`, `presence_penalty`, `stop`, `seed`. |
| `POST` | `/api/generate` | RustAI Studio compatibility endpoint (Chat mode, JSON or SSE). |
| `GET` | `/metrics` | Prometheus exposition metrics (`ns_requests_total`, `ns_requests_failed`, `ns_requests_rejected_backpressure`, `ns_requests_cancelled`, `ns_tokens_generated_total`, `ns_active_requests`, `ns_queued_inference`, `ns_model_loaded`, `ns_process_rss_bytes`, `ns_process_peak_rss_bytes`, `ns_gpu_vram_peak_bytes`). |

## Backpressure, Cancellation & Structured Errors
- Bounded concurrency (`--max-conns`, default `32`) and bounded inference queue (`--max-queued`, default `8`) enforce backpressure with `503 Service Unavailable` (`code: "server_overloaded"` or `"queue_full"`).
- Client socket disconnect during SSE streaming or graceful server shutdown cancels token generation immediately via `CancellationToken`.
- All error responses follow OpenAI structured JSON: `{"error":{"message":"...","type":"...","code":"..."}}`.
