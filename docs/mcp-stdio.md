# Local MCP stdio adapter

`ns_mcp` exposes two narrowly scoped tools using either the **2025-11-25 handshake-based MCP subset** (default) or an opt-in **2026-07-28 stateless MCP subset**. These are separate launch configurations, not automatic compatibility negotiation. A host launches the executable and sends one UTF-8 JSON-RPC 2.0 message per newline; only responses go to stdout. Closing stdin ends the process when the current request finishes. It never spawns another process or opens a user-provided path, URL, or model.

## Run

Build with `cargo build -p ns-cli --bin ns_mcp --locked` in the workspace; the adapter also builds without the server feature. Start a **trusted** Neural Systems daemon separately using `nsr serve <model> --host 127.0.0.1 --port 8080 --alias local`. Configure your MCP client to launch the built executable, e.g.:

```json
{"mcpServers":{"neural_systems":{"command":"ns_mcp","args":["--port","8080"]}}}
```

This example assumes the executable is on PATH. Use an absolute executable path otherwise. Change the numeric port to match the trusted daemon. **Only `ns_models` is exposed by default.** To explicitly permit inference through this adapter, add `"--allow-generate"` to the launch arguments. Only enable it for clients you trust with your local inference budget. Configure per-invocation user approval for the generation tool in the host if desired. Generation sends the supplied prompt to the selected local daemon; pin the port to your own service. Local loopback is not authentication against other local processes. Add `"--protocol","2026-07-28"` for a modern stateless host; use `"--protocol","2025-11-25"` (or omit) for a legacy host.

| Tool | Arguments | Actual production consumer |
|---|---|---|
| `ns_models` | `{}` | `GET /v1/models`; MCP text containing a JSON array of resident model IDs, **not** paths or downloaded model listings. |
| `ns_generate` (opt-in) | Nonempty `model` (up to 256 UTF-8 bytes), nonblank `prompt` (up to 4,096 bytes), integer `max_tokens` (1–64). | `POST /v1/chat/completions`, one user message, greedy, nonstreaming. Returns only generated assistant text; rejects mismatched model, interrupted finish, or inconsistent token usage. |

Unrecognized arguments and tool names are rejected without contacting the daemon. Nothing here installs services, downloads weights, exports files, runs generated code or makes requests to non-loopback hosts.

## Protocol boundary

- [Pinned lifecycle](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle), [stdio binding](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports), and [tool messages](https://modelcontextprotocol.io/specification/2025-11-25/server/tools): `initialize` responds with `2025-11-25` and only the tools capability; the server waits for `notifications/initialized` before tools are callable. A client offering a different version must decide whether to accept the advertised version. Also supports `ping`. Notifications do not elicit normal responses. Request IDs are echoed as strings or exact signed 64-bit integers; unsupported numeric representations are rejected, not rounded.
- The [2026-07-28 basic protocol](https://modelcontextprotocol.io/specification/2026-07-28/basic), [versioning rules](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning), [schema reference](https://modelcontextprotocol.io/specification/2026-07-28/schema), [stdio binding](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio), and [tools](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) were independently consulted for the opt-in modern mode. Every request must provide `params._meta` with `io.modelcontextprotocol/protocolVersion` (exact pinned revision) and `io.modelcontextprotocol/clientCapabilities` (object). `io.modelcontextprotocol/clientInfo` is optional, with string name/version if supplied; the adapter never uses it for authorization. No prior request can satisfy these requirements. An unsupported version returns code -32022 and a data object with requested/supported versions. There is no initialize handshake in this mode.
- Modern `server/discover`, `ping`, `tools/list`, and `tools/call` are implemented. Discovery advertises only the tool capability and one supported revision. Discovery and tool listing carry private zero-TTL cache hints, and successful JSON-RPC results include `resultType: "complete"` with the server implementation identity in result metadata. A tool execution failure also has a complete result but `isError: true`. The catalog is unpaginated; no cursor is issued or accepted. No capability declared by a client can elevate the configured tool permissions.
- Both modes are **partial/interoperability subsets**, not general implementations of MCP. No HTTP MCP transport, ACP, LSP, resources/prompts, task capability, multi-round-trip input requests, subscriptions, progress, extensions, live list-change events, tool streaming, or in-flight cancellation. A host can terminate the adapter; this does not guarantee prompt cancellation of daemon computation. The existing bounded native JSON parser accepts duplicate object member names with last-value semantics; duplicate-name rejection and complete validation of optional metadata/schema extensions are limitations. Do not treat either mode as full protocol conformance.
- Input frames are limited to 32 KiB before LF; oversized frames yield a protocol error and close the adapter. One in-flight call per process; no background tasks. The server never resolves hostnames, follows redirects, reads proxy settings or accepts caller-supplied credentials. Use a trusted loopback daemon. For a daemon started with `--api-key`, set `NS_API_KEY` in the adapter process to the same value. The adapter sends one Bearer header on each HTTP request. An unset variable omits the header. Empty values, whitespace, non-ASCII characters and values over 4096 bytes fail before connecting. Keep keys out of protocol messages and logs. HTTP daemon connections use literal IPv4 loopback, a 2-second connect limit, a 30-second transaction deadline, 8 KiB response headers and a 64 KiB response body. The subset expects the daemon's HTTP/1.1 application/json, Content-Length and connection-close responses; it does not support chunked HTTP. Daemon errors become tool failures, with no raw error-body echo. Multiple adapter processes are separate clients of the resident daemon, not separate model loaders. Global CPU/model admission belongs to the daemon.

## Reproduce verification

Example request for the modern adapter (one line including the terminating LF; use a trusted loopback service):

```json
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ns_models","arguments":{},"_meta":{"io.modelcontextprotocol/protocolVersion":"2026-07-28","io.modelcontextprotocol/clientCapabilities":{}}}}
```

Run builds and real inference through the project's shared resource guard, not concurrently with benchmarks/training. Use the actual target-directory output path, adding `.exe` on Windows.

```text
cargo build --offline --locked -p ns-cli --no-default-features --bin ns_mcp
python scripts/test_phase_v2_mcp_stdio.py <path-to-ns_mcp>
python scripts/test_phase_v2_mcp_stdio.py <path-to-ns_mcp> --live-port 8080
```

The standard-library Python harness speaks real stdio to the production executable and HTTP on ephemeral IPv4 loopback. Offline assertions cover both pinned protocol modes, legacy negotiation and modern discovery/per-request metadata, exact ID echo, framing, tool catalog/permissions, actual payload bytes and schema, bounded inference, errors, incomplete responses and refusal of remote endpoint syntax. The optional live mode lists the daemon's actual resident models and sends a two-token request for the first model through **each** mode. In modern mode each fresh subprocess makes its direct tool call without initialization or prior discovery. A mock HTTP response is *not* evidence of real inference. An EOS-only response is valid and does not establish model quality. See Phase V.2 evidence reports for the actual guarded run results; code and harness additions alone are not verified passes.

### Wave 4 actual evidence
Offline mock-wire harness six explicit groups passed `001305_21512_aaf97861`; `001444_18712_dbb72bd5` ran the six groups again and both real native original RustAI-5M listing and <=2-token generation groups, modern direct requests without initialize and legacy unchanged. Scope does not include full MCP conformance, cancellation or external tools.

Linux guard002350_384_89f535ec also passed all six wire groups and both versioned actual native 5M model listing/generation groups.
