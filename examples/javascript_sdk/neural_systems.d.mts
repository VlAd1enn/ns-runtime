export interface ClientOptions {
  baseUrl?: string;
  apiKey?: string;
  timeoutMs?: number;
}
export interface ChatRequest {
  model: string;
  messages: ReadonlyArray<{ readonly role: "system" | "user" | "assistant"; readonly content: string }>;
  max_tokens?: number;
  temperature?: number;
}
export interface RequestOptions { signal?: AbortSignal }
export interface TokenizerOptions extends RequestOptions { model?: string }
export interface DetokenizerOptions extends TokenizerOptions { skipSpecial?: boolean }
export interface Tokenized { object: "ns.tokens"; model: string; count: number; ids: number[] }
export interface Detokenized { object: "ns.text"; model: string; count: number; text: string }
/** Native bounded JSON subset. Integers must be exact safe JS numbers. */
export type JsonValue = null | boolean | number | string | JsonValue[] | JsonObject;
export interface JsonObject { [key: string]: JsonValue }
export interface ObjectSchema {
  readonly type: "object";
  readonly properties: Readonly<Record<string, StrictSchema>>;
  readonly required: readonly string[];
  readonly additionalProperties: false;
}
export type StrictSchema = ObjectSchema | {readonly type: "array"; readonly items: StrictSchema} |
  {readonly type: "string"; readonly enum?: readonly string[]} |
  {readonly type: "integer"; readonly enum?: readonly number[]} |
  {readonly type: "boolean"; readonly enum?: readonly boolean[]} |
  {readonly type: "null"; readonly enum?: readonly null[]};
export type StructuredFormat = {readonly type: "json_object"} |
  {readonly type: "json_schema"; readonly json_schema: {
    readonly name: string; readonly strict: true; readonly schema: ObjectSchema;
  }};
export interface StructuredCompletion { completion: ChatCompletion; value: JsonObject }
export interface ToolDefinition {
  readonly type: "function";
  readonly function: {readonly name: string; readonly strict: true; readonly parameters: ObjectSchema};
}
export type ToolChoice = "required" | {readonly type: "function"; readonly function: {readonly name: string}};
export interface ToolCall {
  readonly id: string;
  readonly type: "function";
  readonly function: {readonly name: string; readonly arguments: string};
}
export interface ToolMessage { readonly role: "assistant"; readonly content: null; readonly tool_calls: readonly [ToolCall] }
export interface ToolProposalCompletion extends Omit<ChatCompletion,"choices"> {
  choices: [{index: 0; message: ToolMessage; finish_reason: "tool_calls"}];
}
/** Data-only proposal. The SDK does not invoke a function or treat it as trusted. */
export interface ToolProposal { completion: ToolProposalCompletion; call: ToolCall; arguments: JsonObject }
/** Request the native server's last, choices-empty token usage frame before [DONE]. */
export interface StreamOptions extends RequestOptions { includeUsage?: boolean }
export interface ModelInfo {
  id: string;
  object: "model";
  owned_by: "neural_systems";
  architecture: string;
  format: string;
  params: number;
  dtype: string;
  context_length: number;
  backend: string;
  gpu_layers: number;
}
export type FinishReason = "stop" | "length" | "cancelled";
export interface TokenUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}
export interface NativeStats {
  ttft_ms: number;
  prefill_tok_per_sec: number;
  decode_tok_per_sec: number;
  peak_vram_bytes: number;
}
export interface CompletionChoice {
  index: number;
  message: { role: "assistant"; content: string };
  finish_reason: FinishReason;
}
export interface ChatCompletion {
  id: string;
  object: "chat.completion";
  created: number;
  model: string;
  choices: [CompletionChoice, ...CompletionChoice[]];
  usage: TokenUsage;
  ns_stats: NativeStats;
}
interface ChunkHeader {
  id: string;
  object: "chat.completion.chunk";
  created: number;
  model: string;
}
export interface StreamChoice {
  index: number;
  delta: { role?: "assistant"; content?: string };
  finish_reason: FinishReason | null;
}
export interface DeltaChunk extends ChunkHeader {
  choices: [StreamChoice, ...StreamChoice[]];
  usage?: null;
}
export interface UsageChunk extends ChunkHeader {
  choices: [];
  usage: TokenUsage;
}
export type ChatChunk = DeltaChunk | UsageChunk;
export class NeuralSystemsHttpError extends Error {
  readonly status: number;
  readonly code?: string;
  constructor(status: number, message: string, code?: string);
}
export class NeuralSystemsClient {
  constructor(options?: ClientOptions);
  models(options?: RequestOptions): Promise<ModelInfo[]>;
  chat(request: ChatRequest, options?: RequestOptions): Promise<ChatCompletion>;
  tokenize(text: string, options?: TokenizerOptions): Promise<Tokenized>;
  detokenize(ids: readonly number[], options?: DetokenizerOptions): Promise<Detokenized>;
  chatStructured(request: ChatRequest, format: StructuredFormat, options?: RequestOptions): Promise<StructuredCompletion>;
  proposeTool(request: ChatRequest, definitions: readonly ToolDefinition[], choice?: ToolChoice, options?: RequestOptions): Promise<ToolProposal>;
  continueTool(request: ChatRequest, definitions: readonly ToolDefinition[], message: ToolMessage, result: string, options?: RequestOptions): Promise<ChatCompletion>;
  streamChat(request: ChatRequest, options?: StreamOptions): AsyncGenerator<ChatChunk, void, unknown>;
}
