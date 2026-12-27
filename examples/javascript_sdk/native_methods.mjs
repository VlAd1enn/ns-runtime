// Actual public SDK client: deterministic wire fixture or separately owned daemon.
import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {NeuralSystemsClient, NeuralSystemsHttpError} from "./neural_systems.mjs";

const [, , port, mode, referencePath] = process.argv;
const mock = mode === "mock";
const reference = JSON.parse(readFileSync(referencePath,"utf8"));
const client = new NeuralSystemsClient({baseUrl:`http://127.0.0.1:${port}`,timeoutMs:60000,...mock && {apiKey:"fixture-key"}});
const model = reference.model;
const schema = {type:"object",properties:{ok:{type:"boolean"},count:{type:"integer"}},required:["ok","count"],additionalProperties:false};
const format = {type:"json_schema",json_schema:{name:"check",strict:true,schema}};
const tools = [{type:"function",function:{name:"lookup",strict:true,parameters:schema}}];
const content = "Return JSON with exactly ok (boolean) and count (integer). For a tool proposal, return JSON with name lookup and arguments containing ok and count.";
const request = {model,messages:[{role:"user",content}],max_tokens:reference.tokens,temperature:0};
const errorCode = (status,code) => e => e instanceof NeuralSystemsHttpError && e.status===status && e.code===code;
for (const row of reference.rows) {
  const enc=await client.tokenize(row.text,{model});
  assert.deepEqual(enc.ids,row.ids);
  assert.equal((await client.tokenize(row.text)).model,model);
  assert.equal((await client.detokenize(enc.ids,{model})).text,row.decoded);
  assert.equal((await client.detokenize(enc.ids,{model,skipSpecial:true})).text,row.skipped);
}
await assert.rejects(() => client.tokenize("x",{model:"wrong-alias"}),errorCode(404,"model_not_found"));
for (const make of [() => client.tokenize(""), () => client.tokenize("x".repeat(16385)),
  () => client.tokenize("\uD800"), () => client.detokenize([]), () => client.detokenize([1.5]),
  () => client.detokenize([4294967296]), () => client.detokenize(Array(2)),
  () => client.detokenize([1],{skipSpecial:"true"}),
  () => client.chatStructured(request,{...format,json_schema:{...format.json_schema,strict:false}}),
  () => client.chatStructured(request,format,{includeUsage:true}),
  () => client.proposeTool(request,tools,"auto"), () => client.proposeTool(request,[...tools,...tools]),
  () => client.continueTool(request,tools,{role:"assistant",content:null,tool_calls:[]},"x")])
  await assert.rejects(make,TypeError);

if (mock) {
  const good=await client.chatStructured(request,format);
  assert.deepEqual(good.value,{ok:true,count:7});
  assert.equal(good.completion.choices[0].message.content," \n{\"ok\":true,\"count\":7}\n ");
  const proposal=await client.proposeTool(request,tools,{type:"function",function:{name:"lookup"}});
  assert.deepEqual(proposal.arguments,{ok:true,count:7});
  assert.equal((await client.continueTool(request,tools,proposal.completion.choices[0].message,"explicit caller result")).choices[0].message.content,"continued");
  for (const bad of ["bad-count","bad-id","bad-float","bad-duplicate","bad-model","bad-extra"])
    await assert.rejects(() => client.tokenize(bad,{model}),NeuralSystemsHttpError);
  const altered=marker=>({...request,messages:[{role:"user",content:marker}]});
  for (const bad of ["bad-duplicate","bad-float","bad-overflow","bad-schema","bad-fence","bad-trailing","bad-surrogate"])
    await assert.rejects(() => client.chatStructured(altered(bad),format),NeuralSystemsHttpError);
  for (const bad of ["bad-id","bad-name","bad-schema","bad-duplicate","bad-float"])
    await assert.rejects(() => client.proposeTool(altered(bad),tools),NeuralSystemsHttpError);
  await assert.rejects(() => client.chatStructured(altered("server-refusal"),format),e =>
    errorCode(422,"structured_output_invalid")(e) && !String(e).includes("fixture-key"));
  await assert.rejects(() => client.proposeTool(altered("server-refusal"),tools),errorCode(422,"tool_proposal_invalid"));
} else {
  // The independent Python oracle classifies the exact plain generated text.
  // A real trained model may fail, and the 422 must not be called a success.
  for (const f of [{type:"json_object"},format]) {
    const success=f.type==="json_object"?reference.object_ok:reference.schema_ok;
    if(success) {
      const r=await client.chatStructured(request,f);
      assert.equal(r.completion.choices[0].message.content,reference.raw);
      assert.deepEqual(r.completion.usage,reference.usage);
    } else await assert.rejects(() => client.chatStructured(request,f),errorCode(422,"structured_output_invalid"));
  }
  if(reference.tool_ok) {
    const p=await client.proposeTool(request,tools,"required");
    assert.deepEqual(p.arguments,reference.arguments);
    const forced=await client.proposeTool(request,tools,{type:"function",function:{name:"lookup"}});
    assert.deepEqual(forced.arguments,reference.arguments);
    const final=await client.continueTool(request,tools,p.completion.choices[0].message,"explicit caller result");
    assert.equal(final.choices[0].message.role,"assistant");
    assert.notEqual(final.choices[0].finish_reason,"cancelled");
  } else await assert.rejects(() => client.proposeTool(request,tools),errorCode(422,"tool_proposal_invalid"));
}
console.log(`Node native methods PASS (${mode}; object=${!!reference.object_ok}; schema=${!!reference.schema_ok}; tool=${!!reference.tool_ok})`);
