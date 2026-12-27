# Native local Language Server Protocol completion subset

`ns_lsp` is an optional Rust language-server subprocess for editors with an
LSP client. The target is Microsoft's current **LSP 3.18.x** protocol, with
only text synchronization and plain-text completion advertised. It calls a
trusted resident Neural Systems daemon; a separate model is not loaded by the editor
or adapter.

The official [3.18 source specification](https://github.com/microsoft/language-server-protocol/blob/gh-pages/_specifications/lsp/3.18/specification.md),
[initialization/capabilities](https://github.com/microsoft/language-server-protocol/blob/gh-pages/_specifications/lsp/3.18/general/initialize.md),
[positions](https://github.com/microsoft/language-server-protocol/blob/gh-pages/_specifications/lsp/3.18/types/position.md)
and [completion contract](https://github.com/microsoft/language-server-protocol/blob/gh-pages/_specifications/lsp/3.18/language/completion.md)
were consulted. This is a partial protocol implementation, not a complete
semantic Rust language server or LSP compliance certification.

## Run

```text
cargo build --offline --locked -p ns-cli --no-default-features --bin ns_lsp
nsr serve <existing-model> --host 127.0.0.1 --port 8080
ns_lsp --port 8080 --max-tokens 64
```

In an LSP client, launch the absolute built adapter path with numeric port and
configured token cap. No editor configuration is automatically installed or
changed. For Neovim 0.11+ an explicit, per-session Lua example (adjust path and
directory as appropriate) is:

```lua
local id = vim.lsp.start({
  name = "neural-systems-lsp",
  cmd = {"/absolute/path/to/ns_lsp", "--port", "8080", "--max-tokens", "64"},
  root_dir = vim.fn.getcwd(),
})
```

Only enable this server for documents whose prefixes may be sent to the trusted
local daemon. Configure the editor for manual completion invocation and manual
acceptance; LSP's Invoked trigger kind also covers automatic identifier
completion, so the protocol cannot distinguish a human keypress from every
programmatic request. The adapter advertises no trigger characters, declines
trigger kinds 2/3 and does not proactively generate. It sends a suggestion only
in reply to a client request. Client selection/acceptance is outside the
adapter's control; the adapter itself never applies or saves any edit. Disable
automatic invocation in completion plugins if manual-only behavior is desired.
Use a trusted loopback daemon. For a daemon started with `--api-key`, set `NS_API_KEY` in the adapter process to the same value. The adapter sends one Bearer header on each HTTP request. An unset variable omits the header. Empty values, whitespace, non-ASCII characters and values over 4096 bytes fail before connecting. Keep keys out of protocol messages and logs.

| Wire operation | Actual implemented behavior |
|---|---|
| Initialize / initialized / shutdown / exit | Byte-counted UTF-8 JSON-RPC, explicit lifecycle and exit status; only completion and open/close + full sync advertised. No numeric LSP-version negotiation, capabilities determine support. |
| didOpen / didChange / didClose | In-memory text under opaque client URI and monotonically increasing version; full-document changes only. Invalid update or duplicate open invalidates that URI instead of using stale contents. No URI is dereferenced. |
| textDocument/completion | Bounded prefix before captured cursor, sent as real `POST /v1/completions` with deterministic sampling, configured token budget, streaming and final usage. One literal plain text item with a zero-width insertion range, or no item if generation yields no useful text. No snippet, deletion, command, secondary edit, file mutation or semantic analysis. |
| `$/cancelRequest` | Marks exact active request cancelled, worker checks cancellation while reading/writing and closes its socket. Returns LSP -32800. No later stale text item is sent. |

Position encoding is UTF-16 by default; UTF-8 may be selected when explicitly
offered in client capabilities. Character columns beyond line end clamp to
line end. Invalid line indices and offsets splitting a UTF-8 character or
UTF-16 surrogate pair are rejected. LF, CRLF and CR are recognized as line
endings. A valid completion range is a single zero-width point; multiline
generated text is plain text, never an Ex command or snippet.

Only text received through didOpen and didChange is used. A URI is an opaque
key, not a filename/URL to read. Nothing opens the root, discovers a workspace,
invokes tools, executes code, follows redirects, reads proxy settings or sends
requests off numeric IPv4 loopback. A changed or closed document invalidates
any in-flight completion and yields an empty stale result; only one completion
worker is active per adapter. Requests arriving while it is active return
no completion rather than queueing unbounded model work.

Completion SSE is consumed by a bounded worker and validated for one consistent
text-completion identity, normal finish, bounded completion-token usage,
and fully delimited `[DONE]` event; incomplete or malformed output is an
LSP request error, never a partial suggestion. Cancellation stops local
transport work via polling (normally within a 100 ms socket read poll, plus
any bounded connect/processing time); the daemon may stop cooperatively after
a failed write. This is not a hard interruption of a CPU/GPU kernel or proof
of immediate daemon lease release. Shutdown cancels active local work and
returns null; exit without shutdown is unsuccessful.

Caps: 8 KiB ASCII frame headers, 256 KiB UTF-8 frame body, eight synchronized
documents, 32 KiB per document/128 KiB total, URI 2048 bytes, 4096 UTF-8 bytes
of preceding text (UTF-8-boundary-safe truncation), 1..64 generated tokens,
4096 response-text bytes, 64 KiB SSE line/256 KiB wire data, 2 s connect and
30 s transaction deadline. A bounded eight-event input/worker channel prevents
unbounded queued frames. JSON body processing is bounded; duplicate JSON
member names inherit the current core parser's last-value semantics. Incremental
sync, diagnostics, hover, rename/definition, workspace edits, automatic tool
execution, multiple parallel completions, full schema extension validation,
and semantic completions are not implemented. Current editor UI quality and
model-output quality are independent concerns.

## Verification

Use the common resource guard and the actual binary from its target directory:

```text
python -B scripts/test_phase_v2_lsp_stdio.py <path-to-ns_lsp>
python -B scripts/test_phase_v2_lsp_stdio.py <path-to-ns_lsp> --live-port <owned-loopback-daemon-port>
python -B scripts/test_phase_v2_lsp_stdio.py <path-to-ns_lsp> --nvim /usr/bin/nvim --live-port <owned-loopback-daemon-port>
```

The Python standard-library fixture speaks actual byte-framed LSP to the
built binary and records real loopback requests. It covers byte-fragmented
input, Unicode positions, correct edit range and prefix, stale/cancel socket
closure, terminal delimiter rejection, version/size bounds, closed documents,
framing and lifecycle. The optional live mode performs a real resident model
completion (an EOS-only empty result is valid). The optional native Neovim
0.11+ check starts a clean headless editor using its built-in LSP client,
requests completion explicitly and verifies the scratch buffer and changedtick
remain untouched, with the fixture and optionally the real daemon. No
personal source file or user editor config is opened. Results are source and
harness availability until independently executed; refer to guarded evidence
logs for actual passes.

Wave6 guarded actual Windows release build011500_21932_6f1e839a PASS and native original5M live + wire fixture011606_13300_1c80beec exit0. Protocol framing, Unicode UTF8/UTF16, stale/version/cancel/closure and request bounds tested with actual binary and local fixture; actual daemon completion returned zero suggestions (valid EOS-only), one model load and no leaked leases. No full LSP conformance or actual editor productivity/quality claim. Linux native Neovim consumer verification separately pending.

Linux actual headless native Neovim 0.12 built-in LSP consumer guard013400_17260_14248117 PASS both mock fixture and actual original5M daemon request, source scratch buffer untouched, real EOS-only zero suggestions valid, model load1 leases0. No broad editor quality or protocol conformance.
