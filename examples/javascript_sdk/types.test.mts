// Compile only. Exercise the consumer's ESM import, without npm or @types/node.
import { NeuralSystemsClient, NeuralSystemsHttpError } from "./neural_systems.mjs";
import type { ChatRequest, ChatChunk, FinishReason, TokenUsage, StructuredFormat, ToolDefinition } from "./neural_systems.mjs";

export async function transcript(client: NeuralSystemsClient, signal: AbortSignal) {
  const [m] = await client.models({ signal });
  if (!m) throw new Error("no resident model");
  const request = {
    model: m.id,
    messages: [{ role: "user", content: "Explain ownership." }],
    max_tokens: 8,
  } as const satisfies ChatRequest;
  const single = await client.chat(request, { signal });
  const reason: FinishReason = single.choices[0].finish_reason;
  const ms: number = single.ns_stats.ttft_ms;
  let text = "", usage: TokenUsage | undefined;
  for await (const frame of client.streamChat(request, { signal, includeUsage: true })) {
    if (frame.usage) {
      const empty: [] = frame.choices;
      usage = frame.usage;
      void empty;
    } else {
      text += frame.choices[0].delta.content ?? "";
    }
  }
  return { text, ms, reason, usage };
}

export async function nativeMethods(client: NeuralSystemsClient, signal: AbortSignal) {
  const enc = await client.tokenize("hello", { signal });
  const text: string = (await client.detokenize(enc.ids, {model: enc.model, skipSpecial: true})).text;
  const request = {model: enc.model, messages: [{role: "user", content: "Return JSON"}]} as const;
  const schema = {type: "object", properties: {count: {type: "integer"}}, required: ["count"], additionalProperties: false} as const;
  const format = {type:"json_schema",json_schema:{name:"count",strict:true,schema}} as const satisfies StructuredFormat;
  const result = await client.chatStructured(request, format);
  const definitions = [{type:"function",function:{name:"lookup",strict:true,parameters:schema}}] as const satisfies readonly ToolDefinition[];
  const proposal = await client.proposeTool(request, definitions, "required", { signal });
  const continued = await client.continueTool(request, definitions, proposal.completion.choices[0].message, "explicit caller result");
  // @ts-expect-error No floating-schema numeric type in the bounded subset.
  void client.chatStructured(request, {type:"json_schema",json_schema:{name:"bad",strict:true,schema:{...schema,properties:{count:{type:"number"}}}}});
  // @ts-expect-error No arbitrary tool-choice strings or caller executable callback.
  void client.proposeTool(request, definitions, "auto");
  // @ts-expect-error IDs are numbers, not coercible strings.
  void client.detokenize(["12"]);
  // @ts-expect-error Structured output is non-stream only.
  void client.chatStructured(request, format, {includeUsage:true});
  return {text, parsed:result.value, args:proposal.arguments, continued};
}

function negativeCases(client: NeuralSystemsClient, frame: ChatChunk, req: ChatRequest, err: unknown) {
  // @ts-expect-error No tool messages in this client subset.
  void client.chat({ model: "fixture", messages: [{ role: "tool", content: "x" }] });
  // @ts-expect-error Usage options are for streaming only.
  void client.chat(req, { includeUsage: true });
  // @ts-expect-error This must be a boolean, not the string "true".
  void client.streamChat(req, { includeUsage: "true" });
  // @ts-expect-error A final usage-only frame does not have a first choice.
  void frame.choices[0].delta;
  if (err instanceof NeuralSystemsHttpError) {
    const code: string | undefined = err.code;
    void code;
  }
}
void negativeCases;
