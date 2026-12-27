/**
 * Small Node 18+ local client for native ns-server's current v1 routes.
 * No cloud endpoints, package dependencies, or remote model loading.
 */
import { exactJson, validText, validModel, u32, only, responseFormat, structuredValue, toolDefinitions, toolMessage } from "./native_json.mjs";
const MAX_REQUEST = 64 * 1024;
const MAX_RESPONSE = 8 * 1024 * 1024;
const MAX_SSE_EVENT = 128 * 1024;

export class NeuralSystemsHttpError extends Error {
  constructor(status, message, code = undefined) {
    super(message);
    this.name = "NeuralSystemsHttpError";
    this.status = status;
    this.code = code;
  }
}

function boundedInt(value, min, max, name) {
  if (!Number.isSafeInteger(value) || value < min || value > max)
    throw new RangeError(`${name} must be ${min}..${max}`);
  return value;
}

function requestPayload(request, stream, includeUsage = false, format = undefined) {
  if (typeof includeUsage !== "boolean") throw new TypeError("includeUsage must be a boolean");
  if (!request || typeof request !== "object") throw new TypeError("request required");
  const { model, messages, max_tokens = 32, temperature = 0 } = request;
  if (typeof model !== "string" || !model || Buffer.byteLength(model) > 1024)
    throw new TypeError("model must be a nonempty identifier");
  if (!Array.isArray(messages) || messages.length < 1 || messages.length > 64)
    throw new TypeError("1..64 messages required");
  let textBytes = 0;
  const normalized = messages.map(message => {
    if (!message || !["system", "user", "assistant"].includes(message.role) ||
        typeof message.content !== "string")
      throw new TypeError("messages must contain a supported role and string content");
    textBytes += Buffer.byteLength(message.content);
    if (textBytes > MAX_REQUEST) throw new RangeError("messages exceed byte budget");
    return { role: message.role, content: message.content };
  });
  boundedInt(max_tokens, 1, 1024, "max_tokens");
  if (typeof temperature !== "number" || !Number.isFinite(temperature) ||
      temperature < 0 || temperature > 2)
    throw new RangeError("temperature must be finite 0..2");
  const result = JSON.stringify({ model, messages: normalized, max_tokens, temperature, stream,
    ...(format ? { response_format: format } : {}),
    ...(includeUsage ? { stream_options: { include_usage: true } } : {}) });
  if (Buffer.byteLength(result) > MAX_REQUEST) throw new RangeError("JSON request too large");
  return result;
}

function exactRequest(request, options) {
  if (!only(options, ["signal"]) || !only(request, ["model", "messages", "max_tokens", "temperature"]) ||
      !validModel(request.model) || !Array.isArray(request.messages) ||
      !Array.from(request.messages).every(m => only(m, ["role", "content"]) && validText(m.content, 0, MAX_REQUEST)))
    throw new TypeError("unsupported structured chat option");
}

function toolPayload(request, tools, choice, messages = undefined) {
  const base = JSON.parse(requestPayload(request, false));
  if (messages) base.messages = messages;
  if (base.messages.length > 64) throw new RangeError("tool transcript exceeds message limit");
  const body = JSON.stringify({...base, tools, tool_choice: choice, parallel_tool_calls: false});
  if (Buffer.byteLength(body) > MAX_REQUEST) throw new RangeError("JSON request too large");
  return body;
}

function setupAbort(signal, timeoutMs) {
  const controller = new AbortController();
  const onAbort = () => controller.abort(signal.reason);
  if (signal?.aborted) onAbort();
  else signal?.addEventListener("abort", onAbort, { once: true });
  const timer = setTimeout(() => controller.abort(new Error("Neural Systems request timeout")), timeoutMs);
  return {
    signal: controller.signal,
    close() {
      clearTimeout(timer);
      signal?.removeEventListener("abort", onAbort);
      // Also interrupt fetch/read if the consumer breaks out of a stream.
      controller.abort();
    },
  };
}

function checkErrorEvent(value, status, key) {
  if (value && typeof value === "object" && value.error) {
    // Error bodies can echo prompt text or even a supplied Authorization
    // header. Keep the stable code only, never raw untrusted error messages.
    const code = value.error.code;
    throw new NeuralSystemsHttpError(status, "native server error",
      typeof code === "string" && /^[A-Za-z0-9_.-]{1,128}$/.test(code) &&
        (!key || !code.includes(key)) ? code : undefined);
  }
}

function jsonText(value, status) {
  try { return JSON.parse(value); }
  catch { throw new NeuralSystemsHttpError(status, "invalid JSON from native server"); }
}

// Keep the runtime contract in step with neural_systems.d.mts. Do not hand a TS
// caller an unchecked assertion about an arbitrary loopback HTTP response.
const record = v => v !== null && typeof v === "object" && !Array.isArray(v);
const uint = v => Number.isSafeInteger(v) && v >= 0;
const finite = v => Number.isFinite(v) && v >= 0;
const finish = v => v === "stop" || v === "length" || v === "cancelled";
const usage = v => record(v) && uint(v.prompt_tokens) && uint(v.completion_tokens) &&
  uint(v.total_tokens) && v.total_tokens === v.prompt_tokens + v.completion_tokens;
const header = (v, object) => record(v) && v.object === object && typeof v.id === "string" &&
  typeof v.model === "string" && uint(v.created);
const modelInfo = v => record(v) && v.object === "model" && v.owned_by === "neural_systems" &&
  ["id", "architecture", "format", "dtype", "backend"].every(key => typeof v[key] === "string") &&
  ["params", "context_length", "gpu_layers"].every(key => uint(v[key]));
const chatHeader = v => header(v, "chat.completion") && usage(v.usage) &&
  record(v.ns_stats) && uint(v.ns_stats.peak_vram_bytes) &&
  ["ttft_ms", "prefill_tok_per_sec", "decode_tok_per_sec"].every(k => finite(v.ns_stats[k]));
const chatCompletion = v => chatHeader(v) &&
  Array.isArray(v.choices) && v.choices.length > 0 && v.choices.every(c =>
    record(c) && uint(c.index) && finish(c.finish_reason) && record(c.message) &&
    c.message.role === "assistant" && typeof c.message.content === "string");
function validChunk(v, includeUsage) {
  if (!header(v, "chat.completion.chunk") || !Array.isArray(v.choices)) return false;
  if (!v.choices.length) return includeUsage && usage(v.usage);
  return (includeUsage ? v.usage === null : v.usage === undefined) &&
    v.choices.every(c => record(c) && uint(c.index) && (c.finish_reason === null || finish(c.finish_reason)) &&
      record(c.delta) && (c.delta.role === undefined || c.delta.role === "assistant") &&
      (c.delta.content === undefined || typeof c.delta.content === "string"));
}

async function bodyText(response, maximum = MAX_RESPONSE) {
  if (!response.body) throw new NeuralSystemsHttpError(response.status, "missing response body");
  const decoder = new TextDecoder("utf-8", { fatal: true });
  let total = 0;
  let text = "";
  const reader = response.body.getReader();
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) return text + decoder.decode();
      total += value.byteLength;
      if (total > maximum) throw new RangeError("response exceeds byte limit");
      text += decoder.decode(value, { stream: true });
    }
  } finally {
    try { await reader.cancel(); } catch { /* cancellation is best effort */ }
    reader.releaseLock();
  }
}

export class NeuralSystemsClient {
  #base;
  #key;
  #timeout;

  constructor({ baseUrl = "http://127.0.0.1:8080", apiKey, timeoutMs = 30000 } = {}) {
    // WHATWG URL normalizes shorthand, integer and other host spellings.
    // Reject them before parsing to match the documented literal-origin policy.
    if (typeof baseUrl !== "string" || !/^http:\/\/127\.0\.0\.1(?::[0-9]{1,5})?\/?$/.test(baseUrl) ||
        baseUrl.trim() !== baseUrl)
      throw new TypeError("baseUrl must be an HTTP 127.0.0.1 origin");
    const parsed = new URL(baseUrl);
    // Exact literal IPv4 loopback, no DNS/redirect, path, credentials or arbitrary endpoint.
    if (parsed.protocol !== "http:" || parsed.hostname !== "127.0.0.1" ||
        parsed.username || parsed.password || parsed.pathname !== "/" || parsed.search || parsed.hash)
      throw new TypeError("baseUrl must be an HTTP 127.0.0.1 origin");
    if (apiKey !== undefined && (typeof apiKey !== "string" || !apiKey ||
        !/^[\x21-\x7e]{1,2048}$/.test(apiKey)))
      throw new TypeError("apiKey must be 1..2048 printable non-space ASCII bytes");
    this.#base = parsed.origin;
    this.#key = apiKey;
    this.#timeout = boundedInt(timeoutMs, 1, 120000, "timeoutMs");
  }

  async #fetch(path, body, signal) {
    const headers = { Accept: body === undefined ? "application/json" : "application/json, text/event-stream" };
    if (body !== undefined) headers["Content-Type"] = "application/json";
    if (this.#key !== undefined) headers.Authorization = "Bearer " + this.#key;
    const response = await fetch(this.#base + path, {
      method: body === undefined ? "GET" : "POST", body, headers, signal, redirect: "error",
      cache: "no-store",
    });
    if (!response.ok) {
      const text = await bodyText(response);
      const value = jsonText(text, response.status);
      checkErrorEvent(value, response.status, this.#key);
      throw new NeuralSystemsHttpError(response.status, "native HTTP error");
    }
    return response;
  }

  async #json(path, body, signal, strict = undefined) {
    const scope = setupAbort(signal, this.#timeout);
    try {
      const response = await this.#fetch(path, body, scope.signal);
      let value;
      if (strict) {
        if (response.headers.get("content-type")?.split(";")[0].trim().toLowerCase() !== "application/json")
          throw new NeuralSystemsHttpError(response.status, "expected native JSON response");
        const text = await bodyText(response, strict.maxBytes);
        try { value = exactJson(text, strict); }
        catch { throw new NeuralSystemsHttpError(response.status, "invalid JSON from native server"); }
      } else value = jsonText(await bodyText(response), response.status);
      checkErrorEvent(value, response.status, this.#key);
      return value;
    } finally { scope.close(); }
  }

  async models({ signal } = {}) {
    const value = await this.#json("/v1/models", undefined, signal);
    if (value?.object !== "list" || !Array.isArray(value.data) ||
        !value.data.every(modelInfo))
      throw new NeuralSystemsHttpError(200, "invalid model list");
    return value.data;
  }

  async chat(request, { signal } = {}) {
    const value = await this.#json("/v1/chat/completions", requestPayload(request, false), signal);
    if (!chatCompletion(value))
      throw new NeuralSystemsHttpError(200, "invalid chat response");
    return value;
  }

  /** Tokenize unchanged UTF-8 bytes with the resident native tokenizer. */
  async tokenize(text, options = {}) {
    if (!validText(text, 1, 16384) || !only(options, ["model", "signal"]) ||
        (options.model !== undefined && !validModel(options.model)))
      throw new TypeError("invalid resident tokenizer request");
    const { model, signal } = options;
    const value = await this.#json("/v1/tokenize", JSON.stringify({ text, model }), signal, {maxBytes: 512 * 1024});
    if (!only(value, ["object", "model", "count", "ids"]) || value.object !== "ns.tokens" ||
        !validModel(value.model) || (model !== undefined && model !== value.model) ||
        !Array.isArray(value.ids) || value.ids.length > 4096 || value.count !== value.ids.length ||
        !value.ids.every(u32)) throw new NeuralSystemsHttpError(200, "invalid native token response");
    return value;
  }

  async detokenize(ids, options = {}) {
    if (!Array.isArray(ids) || ids.length < 1 || ids.length > 4096 ||
        !Array.from(ids).every(u32) || !only(options, ["model", "signal", "skipSpecial"]) ||
        (options.model !== undefined && !validModel(options.model)) ||
        (options.skipSpecial !== undefined && typeof options.skipSpecial !== "boolean"))
      throw new TypeError("invalid resident detokenizer request");
    const { model, signal, skipSpecial = false } = options;
    const count = ids.length;
    const value = await this.#json("/v1/detokenize", JSON.stringify({ ids: Array.from(ids), model, skip_special: skipSpecial }),
      signal, {maxBytes: 512 * 1024});
    if (!only(value, ["object", "model", "count", "text"]) || value.object !== "ns.text" ||
        !validModel(value.model) || (model !== undefined && model !== value.model) || value.count !== count ||
        !validText(value.text, 0, 65536)) throw new NeuralSystemsHttpError(200, "invalid native decode response");
    return value;
  }

  /** Raw model text must already be a valid whole JSON object. No repair. */
  async chatStructured(request, format, options = {}) {
    exactRequest(request, options);
    const normalized = responseFormat(format);
    const body = requestPayload(request, false, false, normalized);
    const value = await this.#json("/v1/chat/completions", body, options.signal, {maxBytes: 512 * 1024, integers: false});
    if (!chatCompletion(value) || value.model !== request.model || value.choices.length !== 1 ||
        value.choices[0].index !== 0 || value.choices[0].finish_reason === "cancelled")
      throw new NeuralSystemsHttpError(200, "invalid native structured response");
    try { return { completion: value, value: structuredValue(value.choices[0].message.content, normalized) }; }
    catch { throw new NeuralSystemsHttpError(200, "invalid native structured content"); }
  }

  /** One proposal from actual native generation. Never invokes a function. */
  async proposeTool(request, definitions, choice = "required", options = {}) {
    exactRequest(request, options);
    const tools = toolDefinitions(definitions);
    if (choice !== "required" && (!only(choice, ["type", "function"]) || choice.type !== "function" ||
        !only(choice.function, ["name"]) || !tools.some(t => t.function.name === choice.function.name)))
      throw new TypeError("invalid required or forced tool choice");
    if (request.messages.at(-1)?.role !== "user") throw new TypeError("final user message required");
    const body = toolPayload(request, tools, choice);
    const value = await this.#json("/v1/chat/completions", body, options.signal, {maxBytes: 512 * 1024, integers: false});
    if (!chatHeader(value) || value.model !== request.model || !Array.isArray(value.choices) || value.choices.length !== 1 ||
        value.choices[0]?.index !== 0 || value.choices[0]?.finish_reason !== "tool_calls")
      throw new NeuralSystemsHttpError(200, "invalid native tool proposal response");
    try {
      const proposal = toolMessage(value.choices[0].message, tools, "call_" + value.id);
      if (choice !== "required" && proposal.call.function.name !== choice.function.name) throw new TypeError("unexpected tool");
      return {completion: value, ...proposal};
    } catch { throw new NeuralSystemsHttpError(200, "invalid native tool proposal content"); }
  }

  /** Submit only an explicitly caller-supplied result, in the same transcript. */
  async continueTool(request, definitions, message, result, options = {}) {
    exactRequest(request, options);
    if (request.messages.at(-1)?.role !== "user" || !validText(result, 0, 16384) || result.includes("\0"))
      throw new TypeError("final user message and bounded caller tool result required");
    const tools = toolDefinitions(definitions);
    const { call } = toolMessage(message, tools);
    const messages = [...request.messages, message, {role: "tool", tool_call_id: call.id, content: result}];
    const body = toolPayload(request, tools, "none", messages);
    const value = await this.#json("/v1/chat/completions", body, options.signal, {maxBytes: 512 * 1024, integers: false});
    if (!chatCompletion(value) || value.model !== request.model || value.choices.length !== 1 || value.choices[0].index !== 0)
      throw new NeuralSystemsHttpError(200, "invalid native tool continuation response");
    return value;
  }

  /**
   * Yield actual native JSON SSE chunks, including the final finish_reason.
   * Premature EOF without [DONE] is an error. Abort/early return disconnects
   * the client, not a synchronous guarantee native generation has stopped.
   */
  async *streamChat(request, { signal, includeUsage = false } = {}) {
    const body = requestPayload(request, true, includeUsage);
    const scope = setupAbort(signal, this.#timeout);
    let reader;
    try {
      const response = await this.#fetch("/v1/chat/completions", body, scope.signal);
      if (!response.headers.get("content-type")?.toLowerCase().startsWith("text/event-stream") || !response.body)
        throw new NeuralSystemsHttpError(response.status, "expected native SSE stream");
      reader = response.body.getReader();
      const decoder = new TextDecoder("utf-8", { fatal: true });
      let total = 0, pending = "", event = [], eventBytes = 0, sawUsage = false;
      for (;;) {
        const { value, done } = await reader.read();
        if (done) {
          decoder.decode(); // reject an incomplete UTF-8 suffix
          throw new NeuralSystemsHttpError(200, "SSE ended before [DONE]");
        }
        total += value.byteLength;
        if (total > MAX_RESPONSE) throw new RangeError("stream exceeds 8 MiB");
        pending += decoder.decode(value, { stream: true });
        let index;
        while ((index = pending.indexOf("\n")) !== -1) {
          scope.signal.throwIfAborted();
          const line = pending.slice(0, index).replace(/\r$/, "");
          pending = pending.slice(index + 1);
          if (!line) {
            if (!event.length) continue;
            const data = event.join("\n");
            event = []; eventBytes = 0;
            if (data === "[DONE]") {
              if (includeUsage && !sawUsage) throw new NeuralSystemsHttpError(200, "missing final stream usage");
              return;
            }
            const chunk = jsonText(data, 200);
            checkErrorEvent(chunk, 200, this.#key);
            if (sawUsage || !validChunk(chunk, includeUsage))
              throw new NeuralSystemsHttpError(200, "invalid chat stream chunk");
            sawUsage = !!chunk.usage;
            yield chunk;
          } else if (line === "data" || line.startsWith("data:")) {
            const text = line === "data" ? "" : line.slice(5).replace(/^ /, "");
            eventBytes += Buffer.byteLength(text) + 1;
            if (eventBytes > MAX_SSE_EVENT) throw new RangeError("SSE event too large");
            event.push(text);
          }
        }
        if (Buffer.byteLength(pending) > MAX_SSE_EVENT) throw new RangeError("SSE line too large");
      }
    } finally {
      scope.close();
      if (reader) {
        try { await reader.cancel(); } catch { /* cancellation is best effort */ }
        reader.releaseLock();
      }
    }
  }
}
