// Bounded, duplicate-aware native JSON contract. No eval, repair or coercion.
export const record = v => v !== null && typeof v === "object" && !Array.isArray(v);
export const validText = (v, min, max) => typeof v === "string" &&
  !/[\uD800-\uDFFF]/u.test(v) && Buffer.byteLength(v) >= min && Buffer.byteLength(v) <= max;
export const validModel = v => validText(v, 1, 1024) && v.trim().length > 0;
export const u32 = v => Number.isSafeInteger(v) && v >= 0 && v <= 0xffffffff;
export const own = (v, k) => Object.hasOwn(v, k);
export const only = (v, names) => record(v) && Object.keys(v).every(k => names.includes(k));

export function exactJson(source, {
  maxBytes = 512 * 1024, depth = 32, nodes = 16384, array = 4096,
  keys = 64, keyBytes = 128, integers = true,
} = {}) {
  const reject = () => { throw new TypeError("invalid or oversized native JSON"); };
  if (!validText(source, 1, maxBytes)) reject();
  let i = 0, count = 0;
  function ws() { while (/[ \t\r\n]/.test(source[i] ?? "")) i++; }
  function quoted() {
    if (source[i++] !== '"') reject();
    const start = i - 1;
    while (i < source.length) {
      const ch = source[i++];
      if (ch === "\\") { i++; continue; }
      if (ch === '"') {
        const value = JSON.parse(source.slice(start, i));
        if (!validText(value, 0, maxBytes)) reject();
        return value;
      }
    }
    reject();
  }
  // Lexically validate the *entire* number, before JS can round it.
  const number = /-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?/y;
  function value(level) {
    if (++count > nodes || level > depth) reject();
    ws();
    if (source[i] === '"') { quoted(); return; }
    if (source[i] === "{") {
      i++; ws(); const seen = new Set();
      if (source[i] === "}") { i++; return; }
      for (;;) {
        ws(); const name = quoted();
        if (!validText(name, 0, keyBytes) || seen.has(name) || seen.size >= keys) reject();
        seen.add(name); ws(); if (source[i++] !== ":") reject();
        value(level + 1); ws(); const next = source[i++];
        if (next === "}") return;
        if (next !== ",") reject();
      }
    }
    if (source[i] === "[") {
      i++; ws(); let length = 0;
      if (source[i] === "]") { i++; return; }
      for (;;) {
        if (++length > array) reject();
        value(level + 1); ws(); const next = source[i++];
        if (next === "]") return;
        if (next !== ",") reject();
      }
    }
    for (const literal of ["true", "false", "null"]) {
      if (source.startsWith(literal, i)) { i += literal.length; return; }
    }
    number.lastIndex = i;
    const token = number.exec(source)?.[0];
    if (!token) reject();
    const n = Number(token);
    if (!Number.isFinite(n) || Math.abs(n) > Number.MAX_SAFE_INTEGER ||
        (integers && (/[.eE]/.test(token) || !Number.isSafeInteger(n)))) reject();
    i += token.length;
  }
  value(1); ws(); if (i !== source.length) reject();
  return JSON.parse(source);
}

// Match the native server's bounded strict subset, using JS-safe integers.
function scalar(kind, v) {
  return kind === "string" ? validText(v, 0, 32768) :
    kind === "integer" ? Number.isSafeInteger(v) :
      kind === "boolean" ? typeof v === "boolean" : kind === "null" && v === null;
}
function dense(list, maximum) {
  return Array.isArray(list) && list.length <= maximum &&
    Object.keys(list).length === list.length && Array.from({length: list.length}, (_, i) => own(list, i)).every(Boolean);
}
export function responseFormat(format) {
  const bad = () => { throw new TypeError("invalid bounded structured response format"); };
  if (!record(format)) bad();
  if (format.type === "json_object" && only(format, ["type"])) return {type: "json_object"};
  if (format.type !== "json_schema" || !only(format, ["type", "json_schema"])) bad();
  const f = format.json_schema;
  if (!only(f, ["name", "strict", "schema"]) || !validText(f.name, 1, 64) ||
      !/^[A-Za-z0-9_-]+$/.test(f.name) || f.strict !== true) bad();
  let nodes = 0;
  function schema(v, depth) {
    if (++nodes > 64 || depth > 8 || !record(v)) bad();
    if (v.type === "object") {
      if (!only(v, ["type", "properties", "required", "additionalProperties"]) ||
          v.additionalProperties !== false || !record(v.properties) || !dense(v.required, 16)) bad();
      const names = Object.keys(v.properties);
      if (names.length > 16 || v.required.length !== names.length || new Set(v.required).size !== names.length ||
          !names.every(k => validText(k, 0, 128) && v.required.includes(k))) bad();
      // Null prototype prevents __proto__ becoming an implicit mutation.
      const properties = Object.create(null);
      for (const k of names) properties[k] = schema(v.properties[k], depth + 1);
      return {type: "object", properties, required: names, additionalProperties: false};
    }
    if (v.type === "array") {
      if (!only(v, ["type", "items"])) bad();
      return {type: "array", items: schema(v.items, depth + 1)};
    }
    if (!["string", "integer", "boolean", "null"].includes(v.type) || !only(v, ["type", "enum"])) bad();
    if (!own(v, "enum")) return {type: v.type};
    const items = v.enum;
    if (!dense(items, 16) || !items.length || new Set(items).size !== items.length ||
        !items.every(x => scalar(v.type, x) && (typeof x !== "string" || validText(x, 0, 256)))) bad();
    return {type: v.type, enum: [...items]};
  }
  const parsed = schema(f.schema, 1);
  if (parsed.type !== "object") bad();
  return {type: "json_schema", json_schema: {name: f.name, strict: true, schema: parsed}};
}

export function structuredValue(source, format) {
  const output = exactJson(source, {maxBytes: 32768, depth: 9, nodes: 4096, array: 256});
  function accepts(v, s) {
    if (s.type === "object") return record(v) && Object.keys(v).length === s.required.length &&
      s.required.every(k => own(v, k) && accepts(v[k], s.properties[k]));
    if (s.type === "array") return Array.isArray(v) && v.every(x => accepts(x, s.items));
    return scalar(s.type, v) && (!s.enum || s.enum.includes(v));
  }
  if (!record(output) || (format.type === "json_schema" && !accepts(output, format.json_schema.schema)))
    throw new TypeError("native structured output does not match requested schema");
  return output;
}

export function toolDefinitions(tools) {
  if (!dense(tools, 8) || !tools.length) throw new TypeError("1..8 typed tool definitions required");
  const seen = new Set();
  return tools.map(t => {
    if (!only(t, ["type", "function"]) || t.type !== "function" ||
        !only(t.function, ["name", "strict", "parameters"])) throw new TypeError("invalid strict tool definition");
    const f = t.function;
    const normalized = responseFormat({type: "json_schema", json_schema: {name: f.name, strict: f.strict, schema: f.parameters}});
    if (seen.has(f.name)) throw new TypeError("duplicate tool name");
    seen.add(f.name);
    return {type: "function", function: {name: f.name, strict: true, parameters: normalized.json_schema.schema}};
  });
}

export function toolMessage(message, tools, expectedId) {
  if (!only(message, ["role", "content", "tool_calls"]) || message.role !== "assistant" || message.content !== null ||
      !dense(message.tool_calls, 1) || message.tool_calls.length !== 1) throw new TypeError("invalid tool proposal message");
  const call = message.tool_calls[0];
  if (!only(call, ["id", "type", "function"]) || !validText(call.id, 1, 128) ||
      !/^call_ns-(?:0|[1-9][0-9]{0,19})-[1-9][0-9]{0,19}$/.test(call.id) ||
      call.id.slice(8).split("-").some(part => BigInt(part) > 18446744073709551615n) ||
      (expectedId !== undefined && call.id !== expectedId) ||
      call.type !== "function" || !only(call.function, ["name", "arguments"]) ||
      !validText(call.function.arguments, 1, 16384)) throw new TypeError("invalid tool proposal call");
  const selected = tools.find(t => t.function.name === call.function.name);
  if (!selected) throw new TypeError("unknown proposed tool");
  const args = structuredValue(call.function.arguments, {type: "json_schema", json_schema: {schema: selected.function.parameters}});
  return {call, arguments: args};
}
