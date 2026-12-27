// Isolated wire-contract tests; these do not run inference or measure performance.
import assert from "node:assert/strict";
import { once } from "node:events";
import { createServer } from "node:http";
import { test } from "node:test";
import { NeuralSystemsClient, NeuralSystemsHttpError } from "./neural_systems.mjs";

const request = { model: "fixture", messages: [{ role: "user", content: "x" }] };
const header = { object: "chat.completion.chunk", id: "fixture", model: "fixture", created: 1 };
const choice = { index: 0, delta: { content: "x" }, finish_reason: null };
const usage = { prompt_tokens: 2, completion_tokens: 1, total_tokens: 3 };
const delta = { ...header, choices: [choice], usage: null };
const tail = { ...header, choices: [], usage };
const model = { object: "model", id: "fixture", owned_by: "neural_systems", architecture: "fixture",
  format: "r5m", dtype: "F32", backend: "scalar", params: 16, context_length: 128, gpu_layers: 0 };
const completion = { ...header, object: "chat.completion", usage, ns_stats: {
  ttft_ms: 0.1, prefill_tok_per_sec: 1, decode_tok_per_sec: 1, peak_vram_bytes: 0,
}, choices: [{ index: 0, message: { role: "assistant", content: "x" }, finish_reason: "stop" }] };
const sse = frames => frames.map(f => "data: " + JSON.stringify(f) + "\n\n").join("") + "data: [DONE]\n\n";

async function fixture(handler, run) {
  const server = createServer(async (req, res) => {
    try {
      const body = [];
      for await (const part of req) body.push(part);
      const [type, response] = handler(req.url, body.length ? JSON.parse(Buffer.concat(body)) : undefined);
      res.writeHead(200, { "Content-Type": type, Connection: "close" });
      res.end(response);
    } catch { res.writeHead(500); res.end(); }
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  try { await run(new NeuralSystemsClient({ baseUrl: `http://127.0.0.1:${server.address().port}`, timeoutMs: 2000 })); }
  finally {
    const closed = once(server, "close");
    server.close();
    server.closeAllConnections();
    await closed;
  }
}

async function collect(client, options) {
  const frames = [];
  for await (const frame of client.streamChat(request, options)) frames.push(frame);
  return frames;
}

test("sends native stream_options only when opted in and preserves final usage", async () => {
  const requests = [];
  await fixture((path, body) => {
    requests.push({ path, body });
    const frames = body.stream_options ? [delta, tail] : [{ ...header, choices: [choice] }];
    return ["text/event-stream", sse(frames)];
  }, async client => {
    assert.deepEqual(await collect(client, { includeUsage: true }), [delta, tail]);
    assert.equal((await collect(client, {})).length, 1);
    await assert.rejects(() => collect(client, { includeUsage: "yes" }), TypeError);
  });
  assert.equal(requests.length, 2);
  assert.equal(requests[0].path, "/v1/chat/completions");
  assert.deepEqual(requests[0].body.stream_options, { include_usage: true });
  assert.equal(requests[0].body.stream, true);
  assert.equal("stream_options" in requests[1].body, false);
});

test("refuses malformed choice, absent/duplicate usage and inconsistent totals", async () => {
  const samples = [
    [delta], [delta, tail, tail], [delta, tail, delta], [{ ...delta, choices: [{ ...choice, delta: { content: 3 } }] }, tail],
    [delta, { ...tail, usage: { ...usage, total_tokens: 0 } }], [{ ...delta, created: "bad" }, tail],
  ];
  let i = 0;
  await fixture(() => ["text/event-stream", sse(samples[i++])], async client => {
    for (const _ of samples) await assert.rejects(() => collect(client, { includeUsage: true }),
      error => error instanceof NeuralSystemsHttpError && error.status === 200 && /usage|chunk/.test(error.message));
  });
  assert.equal(i, samples.length);
});

test("checked JSON fields match the declared native model and completion", async () => {
  let valid = true;
  await fixture(path => ["application/json", JSON.stringify(path === "/v1/models"
    ? { object: "list", data: [valid ? model : { ...model, params: "16" }] }
    : valid ? completion : { ...completion, ns_stats: {} })], async client => {
    assert.deepEqual(await client.models(), [model]);
    assert.deepEqual(await client.chat(request), completion);
    valid = false;
    await assert.rejects(() => client.models(), NeuralSystemsHttpError);
    await assert.rejects(() => client.chat(request), NeuralSystemsHttpError);
  });
});

test("does not accept hosts normalized to loopback or URLs with embedded whitespace", () => {
  for (const host of ["127.1", "2130706433", "0x7f000001", "127.0.0.1/other/..", "127.0.0.1\n"]) {
    assert.throws(() => new NeuralSystemsClient({ baseUrl: "http://" + host }), TypeError);
  }
});
