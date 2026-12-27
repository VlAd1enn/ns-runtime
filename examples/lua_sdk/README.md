# Standalone Neural Systems LuaJIT local SDK

This is a general LuaJIT library, independent of Neovim/Vim. It speaks the existing local Neural Systems HTTP and SSE endpoints to a running native daemon. It does not load or execute another model runtime.

## Dependencies and use

Linux LuaJIT 2.1, system libcurl.so.4 exposing named easy options and HTTP protocol restriction (libcurl 7.85+), and the native server. No LuaSocket, cjson, npm, Python, Neovim or shell subprocess is needed at runtime. The independent Python harnesses are tests only. No package installation is performed. Plain PUC Lua cannot use this FFI transport; native Windows execution was not validated.

Run from this directory, or add its ?.lua to your application's module path:

~~~lua
local NS = require("neural_systems")
local client = NS.new{port=8080, timeout_ms=30000}
local models = client:models()
local model = models[1].id
local answer = client:chat(model, {
   {role="user", content="Explain ownership in Rust."}
}, {max_tokens=32, temperature=0})
print(answer.choices[1].message.content)

client:stream_chat(model, {
   {role="user", content="Explain ownership."}
}, {max_tokens=32}, function(chunk)
   io.write(chunk)
end)

local id = client:create_session()
local ok, err = pcall(function()
   client:turn(id, "Remember the name MAPLE.", {max_tokens=16})
   local final = client:stream_turn(id, "What name?", {max_tokens=16},
       function(chunk) io.write(chunk) end)
   print(final.usage.reused_prefix_tokens)
end)
client:close_session(id)
if not ok then error(err) end
~~~

Methods generate(model,prompt,opts) and stream_generate(model,prompt,opts,on_chunk) call native text completions. status(), models(), sessions(), snapshot(id), restore(snapshot), close_session(id), and cancel_session(id) use the corresponding local server routes. The named stream returns the committed native result only after matching all streamed text and receiving a valid terminal event and DONE. Stateless stream returns the accumulated native text, model, ID and finish reason. Result arrays are Lua 1-based; JSON null is exposed as NS.null. Restore accepts the SDK's decoded snapshot (including marked JSON array), not an arbitrary untyped Lua table.

An optional api_key is used as an in-memory local bearer header, never passed through another process or printed by the SDK. It is not stored in a public client property. Do not put credentials in prompts or share them in logs. The endpoint is fixed numeric IPv4 loopback; configure only the valid numeric port. No external URL, DNS, shell invocation, redirects, proxy, generated code execution or arbitrary SDK tool route. The transport independently allowlists its fixed native method/path pairs.

Strict UTF-8/JSON decoding rejects malformed JSON, duplicate keys, invalid surrogates, nonfinite or excessively large numbers. Requests are bounded to 64 KiB (128 KiB for tokenizer endpoints), responses to 1 MiB, SSE event/line to 64 KiB, headers to 16 KiB, and requests to 1-120000 ms. Token budget is 1-1024 for stateless requests and 1-512 for named turns; stateless temperature 0-2, named server uses greedy sampling with optional reuse_prefix flag. Model loading/residency, RAM/VRAM/thread budgets and actual context limits remain controlled by the daemon. Native direct model loading is not implemented in this HTTP SDK.

## Resident tokenizer, structured JSON and typed proposals

```lua
local encoded=client:tokenize("  Hello Rust\n",{model=model})
local decoded=client:detokenize(encoded.ids,{model=model,skip_special=true})
local schema={type="object",properties={count={type="integer"}},required={"count"},additionalProperties=false}
local history={{role="user",content="Return JSON with exactly an integer count."}}
local structured=client:chat_structured(model,history,{type="json_schema",json_schema={name="count",strict=true,schema=schema}},{max_tokens=32})
-- structured.value is checked JSON; structured.completion contains exact native text.

local definitions={{type="function",["function"]={name="count",strict=true,parameters=schema}}}
local tool_history={{role="user",content="Return JSON with name count and arguments containing integer count."}}
local proposal=client:propose_tool(model,tool_history,definitions,"required",{max_tokens=32})
-- Untrusted proposed data, no tool is invoked by the SDK.
local continued=client:continue_tool(model,tool_history,definitions,proposal.completion.choices[1].message,"No action was performed.",{max_tokens=32})
```

Tokenization uses the existing model without a generation lease. Lua lists (including explicitly marked `NS.array` tables) are checked for sparse/invalid IDs, unlike arbitrary Lua object coercion. `chat_structured` and `propose_tool` are bounded nonstreaming methods; duplicate keys, invalid integer lexemes, unsafe integer precision, invalid complete JSON documents and schema mismatches fail closed. Native i64 range is intentionally narrowed to Lua's exact safe integers. No extraction from Markdown or retry. A trained model might fail to produce valid JSON; a native 422 is a refusal, not successful structured generation. `propose_tool` returns one required/forced typed, validated candidate and original envelope. `continue_tool` accepts a caller's explicit textual result and matching original proposal/allowlist; no execution, tool calling loop, implicit result or trust in supplied data.

Failures raise an error, not a result; use pcall and inspect error table kind, status, and optional sanitized native code. In particular HTTP error, transport timeout, malformed/incomplete SSE and callback abort are distinct. Returning false from a streaming callback aborts the client transfer with kind="client_aborted"; it does not fabricate a successful final result. cancel_session(id) issues the explicit native cancellation request and returns its boolean acknowledgement. A false acknowledgement can mean there is no active turn or completion raced with cancellation. The synchronous SDK does not guarantee simultaneous operations within one Lua thread. An independent client can issue cancellation against the known session ID; verify the terminal result/history before retrying an ambiguous turn. Close owned sessions explicitly, including on errors. No automatic retries of failed generation.

## Verification

From this directory, against the independent bounded local fixture:

~~~sh
python3 -B run_fixture.py --lua /usr/bin/luajit
~~~

The fixture checks the actual FFI HTTP path, auth header, UTF-8 JSON, redirect refusal, frame fragmentation, malformed/truncated SSE, callback abort, named lifecycle, and a deterministic active cancellation acknowledgement from fixture state. This is not a real-model interruption test.

Against an already running authorized native daemon with exactly one loaded model and zero prior leases:

~~~sh
luajit -E smoke.lua 8080
~~~

The `run_live.py` harness can also be run against a local `nsr` binary and model to check JSON/SSE parity and session lifecycle cleanup.
