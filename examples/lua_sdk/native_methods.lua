-- Actual SDK methods against independent fixture or an owned native daemon.
local NS,J=require("neural_systems"),require("ns_json")
local mode=arg[2]
local mock=mode=="mock"
local file=assert(io.open(arg[3],"rb")); local ref=J.decode(file:read("*a")); file:close()
local client=NS.new{port=assert(tonumber(arg[1])),timeout_ms=60000,api_key=mock and "fixture-key" or nil}
local model=ref.model
local schema={type="object",properties={ok={type="boolean"},count={type="integer"}},required={"ok","count"},additionalProperties=false}
local format={type="json_schema",json_schema={name="check",strict=true,schema=schema}}
local tools={{type="function",["function"]={name="lookup",strict=true,parameters=schema}}}
local history={{role="user",content="Return JSON with exactly ok (boolean) and count (integer). For a tool proposal, return JSON with name lookup and arguments containing ok and count."}}
local opts={max_tokens=ref.tokens,temperature=0}
local function rejects(fn,status,code)
  local ok,e=pcall(fn); assert(not ok,"expected rejection")
  if status then assert(type(e)=="table" and e.status==status and (not code or e.code==code),tostring(e)) end
  assert(not tostring(e):find("fixture-key",1,true),"credential in error")
end
for _,row in ipairs(ref.rows) do
  local enc=client:tokenize(row.text,{model=model})
  assert(J.encode(enc.ids)==J.encode(row.ids))
  assert(client:tokenize(row.text).model==model)
  assert(client:detokenize(enc.ids,{model=model}).text==row.decoded)
  assert(client:detokenize(enc.ids,{model=model,skip_special=true}).text==row.skipped)
end
rejects(function() client:tokenize("x",{model="wrong-alias"}) end,404,"model_not_found")
for _,fn in ipairs({function() client:tokenize("") end,function() client:tokenize(string.rep("x",16385)) end,
  function() client:tokenize("\255") end,function() client:detokenize({}) end,function() client:detokenize({1.5}) end,
  function() client:detokenize({4294967296}) end,function() client:detokenize({[2]=1}) end,
  function() client:detokenize({1},{skip_special="true"}) end,
  function() client:chat_structured(model,history,{type="json_schema",json_schema={name="check",strict=false,schema=schema}},opts) end,
  function() client:chat_structured(model,history,format,{stream=true}) end,
  function() client:propose_tool(model,history,tools,"auto",opts) end,
  function() client:propose_tool(model,history,{tools[1],tools[1]},nil,opts) end,
  function() client:continue_tool(model,history,tools,{role="assistant",content=J.null,tool_calls={}},"x",opts) end}) do rejects(fn) end
if mock then
  local good=client:chat_structured(model,history,format,opts)
  assert(good.value.ok==true and good.value.count==7)
  assert(good.completion.choices[1].message.content==" \n{\"ok\":true,\"count\":7}\n ")
  local p=client:propose_tool(model,history,tools,{type="function",["function"]={name="lookup"}},opts)
  assert(p.arguments.ok==true and p.arguments.count==7)
  assert(client:continue_tool(model,history,tools,p.completion.choices[1].message,"explicit caller result",opts).choices[1].message.content=="continued")
  for _,bad in ipairs({"bad-count","bad-id","bad-float","bad-duplicate","bad-model","bad-extra"}) do
    rejects(function() client:tokenize(bad,{model=model}) end)
  end
  local function marker(s) return {{role="user",content=s}} end
  for _,bad in ipairs({"bad-duplicate","bad-float","bad-overflow","bad-schema","bad-fence","bad-trailing","bad-surrogate"}) do
    rejects(function() client:chat_structured(model,marker(bad),format,opts) end)
  end
  for _,bad in ipairs({"bad-id","bad-name","bad-schema","bad-duplicate","bad-float"}) do
    rejects(function() client:propose_tool(model,marker(bad),tools,nil,opts) end)
  end
  rejects(function() client:chat_structured(model,marker("server-refusal"),format,opts) end,422,"structured_output_invalid")
  rejects(function() client:propose_tool(model,marker("server-refusal"),tools,nil,opts) end,422,"tool_proposal_invalid")
else
  for _,f in ipairs({{type="json_object"},format}) do
    local success=(f.type=="json_object" and ref.object_ok) or (f.type=="json_schema" and ref.schema_ok)
    if success then
      local r=client:chat_structured(model,history,f,opts)
      assert(r.completion.choices[1].message.content==ref.raw and J.encode(r.completion.usage)==J.encode(ref.usage))
    else rejects(function() client:chat_structured(model,history,f,opts) end,422,"structured_output_invalid") end
  end
  if ref.tool_ok then
    local p=client:propose_tool(model,history,tools,"required",opts)
    assert(J.encode(p.arguments)==J.encode(ref.arguments))
    local forced=client:propose_tool(model,history,tools,{type="function",["function"]={name="lookup"}},opts)
    assert(J.encode(forced.arguments)==J.encode(ref.arguments))
    local final=client:continue_tool(model,history,tools,p.completion.choices[1].message,"explicit caller result",opts)
    assert(final.choices[1].message.role=="assistant" and final.choices[1].finish_reason~="cancelled")
  else rejects(function() client:propose_tool(model,history,tools,nil,opts) end,422,"tool_proposal_invalid") end
end
print("LuaJIT native methods PASS",mode,"object",ref.object_ok,"schema",ref.schema_ok,"tool",ref.tool_ok)
