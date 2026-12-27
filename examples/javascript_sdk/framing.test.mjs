// Isolated transport-edge regressions only, not a model-backed acceptance test.
import assert from "node:assert/strict";
import { createServer } from "node:http";
import { once } from "node:events";
import { test } from "node:test";
import { NeuralSystemsClient, NeuralSystemsHttpError } from "./neural_systems.mjs";

const request = { model: "fixture", messages: [{ role: "user", content: "x" }] };
const chunk = {
  object: "chat.completion.chunk", id: "fixture", model: "fixture", created: 1,
  choices: [{ index: 0, delta: { content: "Æ猫" }, finish_reason: null }],
};

async function withFixture(write, run) {
  const server = createServer((_req, res) => {
    res.writeHead(200, {
      "Content-Type": "text/event-stream; charset=utf-8",
      "Connection": "close",
    });
    write(res);
  });
  server.listen(0, "127.0.0.1");
  await once(server, "listening");
  const client = new NeuralSystemsClient({
    baseUrl: `http://127.0.0.1:${server.address().port}`, timeoutMs: 2000,
  });
  try { await run(client); }
  finally {
    server.close();
    server.closeAllConnections();
    await once(server, "close");
  }
}

async function collect(client) {
  const result = [];
  for await (const item of client.streamChat(request)) result.push(item);
  return result;
}

test("recognizes fragmented UTF-8/CRLF and native DONE", async () => {
  const bytes = Buffer.from(`data: ${JSON.stringify(chunk)}\r\n\r\ndata: [DONE]\r\n\r\n`);
  await withFixture(res => {
    // Split inside the multibyte character, then split between CR and LF.
    const pos = bytes.indexOf(Buffer.from("猫"));
    const split = bytes.indexOf(Buffer.from("\r\n"));
    res.write(bytes.subarray(0, pos + 1));
    setTimeout(() => {
      res.write(bytes.subarray(pos + 1, split + 1));
      setTimeout(() => res.end(bytes.subarray(split + 1)), 10);
    }, 10);
  }, async client => assert.deepEqual(await collect(client), [chunk]));
});

test("rejects EOF without DONE, native error event and malformed JSON", async () => {
  for (const stream of [
    `data: ${JSON.stringify(chunk)}\n\n`,
    "data: {\"error\":{\"message\":\"failure\",\"code\":\"fixture_error\"}}\n\ndata: [DONE]\n\n",
    "data: {bad json}\n\n",
  ]) {
    await withFixture(res => res.end(stream),
      async client => assert.rejects(() => collect(client), NeuralSystemsHttpError));
  }
});
