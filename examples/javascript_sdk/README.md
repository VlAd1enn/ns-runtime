# JavaScript / TypeScript local API client

Dependency-free Node 18+ ES module bound to the existing native daemon, not a local JavaScript inference engine. The client calls only fixed inspected `ns-server` v1 routes: `GET /v1/models`, `POST /v1/chat/completions` (JSON or SSE), and the native resident `/v1/tokenize` and `/v1/detokenize`. It enforces literal HTTP 127.0.0.1 origins, refuses redirects, supports an optional supplied bearer key, bounds request/response sizes, threads through caller AbortSignal and has a configurable timeout. Type declarations for the exercised subset are provided; no npm package installation or compilation is required for JavaScript itself.

With your local native server already running:

```javascript
import { NeuralSystemsClient } from "./neural_systems.mjs";

const client = new NeuralSystemsClient({baseUrl: "http://127.0.0.1:8080"});
const models = await client.models();
const request = {
  model: models[0].id,
  messages: [{role: "user", content: "Explain ownership."}],
  max_tokens: 32, temperature: 0,
};
const result = await client.chat(request);
console.log(result.choices[0].message.content);

const stop = new AbortController();
for await (const chunk of client.streamChat(request, {signal: stop.signal})) {
  process.stdout.write(chunk.choices[0]?.delta?.content ?? "");
}
```

Actual native SSE is sent as UTF-8 data frames (`data: <JSON>\n\n`) and ends with `data: [DONE]\n\n`. The client parses incrementally across fragment boundaries and CRLF, treats malformed JSON, native structured errors and EOF without [DONE] as errors, and yields native chunks with their finish reasons. Early iterator return, abort, and timeout disconnect the **client**. Disconnection invokes the server's existing cooperative behavior when the server observes it; the client neither guarantees immediate server cancellation nor fakes a cancellation response. Chat output uses the exact server payload, including native usage/stats when provided.

Chat request caps: 64 messages, max 64 KiB encoded JSON, model ID up to 1024 bytes, 1..1024 requested tokens, finite temperature 0..2. Response cap 8 MiB (512 KiB for the new native methods), SSE event cap 128 KiB, timeout 1..120000 ms. The host still controls context, resource admission and lifetime. Use a fresh loopback daemon or an existing authorized local service. This wrapper does not implement full upstream API compatibility, remote HTTPS, autonomous tool execution, model management, protocol plugins, standalone tokenizer/model loading, or server-session cancellation.

## Resident tokenizer, structured JSON and typed proposals

```javascript
const encoded = await client.tokenize("  Hello Rust\n", {model: models[0].id});
const decoded = await client.detokenize(encoded.ids, {model: encoded.model, skipSpecial: true});
const schema = {type: "object", properties: {count: {type: "integer"}}, required: ["count"], additionalProperties: false};
const jsonRequest = {...request, messages: [{role:"user",content:"Return JSON with exactly an integer count."}]};
const structured = await client.chatStructured(jsonRequest, {type:"json_schema",json_schema:{name:"count",strict:true,schema}});
// structured.value is validated exact JSON; structured.completion retains the original native model text.

const definitions = [{type:"function",function:{name:"count",strict:true,parameters:schema}}];
const toolRequest = {...request, messages: [{role:"user",content:"Return JSON with name count and arguments containing integer count."}]};
const proposal = await client.proposeTool(toolRequest, definitions);
// The proposal contains untrusted data only. Review it before any action.
// This explicit sample continuation involves no executed function or code.
const continued = await client.continueTool(toolRequest, definitions, proposal.completion.choices[0].message, "No action was performed.");
```

The SDK uses the already resident tokenizer; no inference lease/model copy is needed. It preserves exact input UTF-8 bytes and returned native text (not necessarily an invertible transform), checks aliases, counts, u32 IDs, and bounds. `chatStructured` is nonstreaming only, accepts `json_object` or the documented strict `json_schema` subset, and independently checks the entire received raw model text: no fences, repairs, partial extraction or duplicate keys. Integers must fit JavaScript's exact safe range, narrower than the native i64 parser. A model can reject with HTTP 422 `structured_output_invalid`; unsupported clauses or malformed responses also fail, never silently succeed. `proposeTool` supports only one required or forced strict typed function proposal, validates the requested name and complete arguments, and returns both original native envelope and parsed arguments. `continueTool` requires the caller's original text history, same allowlist, exact proposal message and explicit tool result string. No automatic execution, retries, tool enumeration, arbitrary dispatch, persistent server call registration, or authority to act on a proposal. Each method is independent and can reject. Never put secrets into prompts or tool results. The SDK suppresses arbitrary server error messages and keeps only bounded sanitized native error codes.

## Native Integration Smoke Test

Build `nsr` with the `server` feature, then run the smoke test against the fresh binary:

```powershell
cargo build --locked -p ns-cli --bin nsr --features server
python -B examples/javascript_sdk/run_smoke.py --nsr target/debug/nsr.exe
```

The smoke test checks the actual native model, completion stats and final SSE token usage. For accounting, pass `{ includeUsage: true }` to `streamChat`: delta/finish frames then carry `usage: null`, and the last JSON frame carries `choices: []` plus prompt, completion and total token counts. The iterator rejects a missing, duplicated, misplaced or malformed usage trailer rather than inventing counts. A cancelled stream may end before final usage is available. Model listing and chat/SSE responses are shape-checked before reaching callers. This is a deliberately bounded **native** contract, not arbitrary compatibility with third-party OpenAI-like services.

## TypeScript consumer check

The `.d.mts` declarations describe the actual Node ESM entry point. The strict positive/negative fixture checks readonly requests, assistant messages, finish reasons, native stats, and discrimination between delta and usage frames with unchecked indexed access enabled. It requires a preinstalled TypeScript compiler; do not invoke a package installer. The default Node JavaScript path does **not** need TypeScript. From the repository root:

```sh
tsc --project examples/javascript_sdk/tsconfig.json
node --test examples/javascript_sdk/framing.test.mjs examples/javascript_sdk/contracts.test.mjs
```

An alternate offline command is `node <absolute-path-to-installed-typescript>/bin/tsc --project examples/javascript_sdk/tsconfig.json`. This compiles the consumer without emitting files or requiring `@types/node`. It does not statically check the JavaScript implementation or start a model; run the independent runtime tests as well.


Transport parser edge regressions (synthetic loopback responses only, not a native inference or API-conformance test): `node --test examples/javascript_sdk/framing.test.mjs`. They deliberately split UTF-8/CRLF and exercise missing [DONE], native-style error frames and malformed JSON.
