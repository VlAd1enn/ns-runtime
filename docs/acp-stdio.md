# ACP v1 local, text-only conversation adapter

`ns_acp` is an opt-in Rust stdio bridge to an already-running, trusted
Neural Systems daemon. It provides a narrowly scoped, model-backed ACP v1
conversation path for an editor or other host. It does **not** act as an
autonomous filesystem/terminal coding agent.

## Run and protocol contract

The official [ACP v1 initialization](https://agentclientprotocol.com/protocol/v1/initialization),
[session setup](https://agentclientprotocol.com/protocol/v1/session-setup),
[prompt turn](https://agentclientprotocol.com/protocol/v1/prompt-turn),
[content](https://agentclientprotocol.com/protocol/v1/content),
[transport](https://agentclientprotocol.com/protocol/v1/transports) and
[schema](https://agentclientprotocol.com/protocol/v1/schema) were consulted.
This targets stable major version 1 (not v2 preview). Only newline-delimited
UTF-8 JSON-RPC is written to stdout; diagnostics go to stderr.

```text
cargo build --offline --locked -p ns-cli --no-default-features --bin ns_acp
nsr serve <existing-model> --host 127.0.0.1 --port 8080
ns_acp --port 8080 --max-tokens 64
```

In an ACP host, configure the built executable path as the agent subprocess
with the numeric port and token cap as arguments. The daemon must already be
resident and allow its own named-session routes. The adapter does not open a
checkpoint or spawn a second model; it does not install or configure the editor.
Use a trusted loopback daemon. For a daemon started with `--api-key`, set `NS_API_KEY` in the adapter process to the same value. The adapter sends one Bearer header on each HTTP request. An unset variable omits the header. Empty values, whitespace, non-ASCII characters and values over 4096 bytes fail before connecting. Keep keys out of protocol messages and logs. The daemon’s
short session handles are not credentials, and all its admitted clients operate
within that principal. Never restart/reuse the daemon port while this adapter
retains sessions; close the adapter first. Daemon IDs are process-scoped and the
adapter cannot establish continuity across a daemon restart.

| ACP operation | Actual production consumer |
|---|---|
| `initialize` | Negotiates integer protocolVersion 1; advertises no model loading/session recovery, no nontext media/embedded context, no remote MCP, no auth methods; advertises session close. |
| `session/new` | Creates a lease with `POST /v1/sessions`; opaque client ID maps to an owned daemon ID. Required absolute `cwd` is checked lexically and discarded, never opened. Only empty `mcpServers` accepted. |
| `session/prompt` | `POST /v1/sessions/s-N/stream` sends bounded prompt and configured greedy token cap. Ordered model deltas become genuine `session/update` agent message chunks; same message ID throughout. Multi-turn history stays inside the daemon's session. |
| `session/cancel` | Concurrent notification. Waits for accepted-turn SSE header if needed, then sends one `POST /v1/sessions/s-N/cancel`; an actual terminal daemon cancellation error produces the original prompt's cancelled stop reason. A late cancellation cannot undo committed history. |
| `session/close` | If active on that session, requests cancellation and waits for terminal outcome, then deletes the owned lease. Idle close deletes directly. |

Model output is a text suggestion only. No generated text invokes a command,
tool, patch or file operation. Client-supplied capabilities cannot change this.
Text blocks are concatenated; resource-link references may enter the prompt as
literal name/URI metadata with an explicit statement that the contents are
unavailable. The adapter never dereferences URLs or reads paths, including
resources, CWD and external MCP server instructions. Other content types or
nonempty MCP declarations are rejected before contacting the daemon. This
restricted resource-link behavior is not a full resource-access implementation.

The client must await each response before beginning another prompt turn. Four
owned session handles maximum (the daemon may impose a lower capacity, default
one resident session); one in-flight prompt per adapter. During a prompt, other
session allocation/closure is rejected as busy; close of the active session is
supported. A 16-event bounded channel connects the stdio reader and turn worker
to one actor that owns all responses/state. A cancellation for another session
or an idle session has no effect; notifications get no RPC response.

Physical cancellation is cooperative through the existing daemon. The
adapter emits `cancelled` only if a requested cancellation is observed in the
terminal stream. A confirmed complete result reports `max_tokens` at the
configured cap and `end_turn` below it (the daemon exposes token counts, not a
separate EOS-vs-length cause at the exact cap). A missing or malformed terminal
frame, daemon error or transport failure is reported as an RPC error, and the
affected session is retired instead of replaying an uncertain request. No
fabricated thinking/progress, implicit retry or inference-success claim on
truncation. Terminal text must match actual streamed deltas and token usage
must respect the configured budget. Clean EOF and output failure attempt
bounded deletion of owned leases, including active work. A kill, network
failure or lost creation response can leave the daemon lease unconfirmed;
inspect the daemon's local session catalog and use explicit deletion if needed.

Caps: 32 KiB including newline per stdio frame, 4096 UTF-8 prompt bytes,
1..64 generated tokens, 8 KiB accumulated response text, 8 KiB HTTP headers,
64 KiB JSON/individual SSE line, 256 KiB streamed wire data, 2 s connection
deadline, 45 s absolute generation transaction and bounded 3 s
cancel/delete calls. Only fixed named-session routes over numeric IPv4
loopback, no DNS, redirects, proxy credentials or caller-provided HTTP headers.
The host must keep reading stdout to permit progress. A blocked stdout,
server restart, hard kernel interruption, cross-user isolation, complete ACP
schema/metadata validation (existing JSON parser uses last duplicate key),
persistent session recovery, parallel turns within one adapter, tool/approval
messages, arbitrary MCP subprocesses and ACP v2 are not implemented or certified.
This is a **partial ACP v1 interoperability subset**, not protocol compliance.

## Independent reproduction

Use the project's shared resource guard and the actual built binary:

```text
python -B scripts/test_phase_v2_acp_stdio.py <path-to-ns_acp>
python -B scripts/test_phase_v2_acp_stdio.py <path-to-ns_acp> --live-port <owned-loopback-daemon-port>
```

The standard-library Python harness speaks ACP stdio to the actual adapter;
its ephemeral local HTTP fixture checks exact real routes, multiple separate
sessions, actual streaming chunks, malformed/oversize input, default denial of
MCP execution, resource-link literal forwarding, cancellation after a chunk
and before HTTP headers, active closure, truncated-stream retirement and EOF
cleanup. The optional live mode performs two sequential native model-backed
turns in one actual lease and closes it. Fixture cancellation is a concurrent
adapter-to-daemon mechanism check, not proof of kernel-level interruption or
real model cancellation latency. Only root's guarded evidence logs establish
which checks actually passed.

### Actual guarded fifth-wave scope
`004307_20944_5f3612c0` no-default ns_acp build passed. Independent actual stdio fixture plus original5M daemon `004325_21340_08e880a7` exit0: initialization, independent sessions, streamed chunks, active and pre-admission cancel via fixture concurrent HTTP routes, close-active, truncated-stream retirement/EOF cleanup; real native original5M 2 sequential two-token turns, one model load and zero remaining leases. Model/tokenizer/binary hashes checked. Fixture cancellation not actual device-level live latency, not full ACP or coding/tool capabilities.

Linux native real original5M and fixture repeat guard005404_17320_679fd450 PASS, one load zero remaining leases, original hashes preserved. No Linux CUDA device proof or general ACP conformance.
