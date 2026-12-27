-- Standalone local LuaJIT SDK (not a Neovim plugin).
local J,H,S=require("ns_json"),require("ns_http"),require("ns_structured")
local M={}
local Client={}; Client.__index=Client
-- Keep credentials and transport settings off public client tables.
local configs=setmetatable({}, {__mode="k"})
local function check(ok,msg) if not ok then error(msg,3) end end
local function contract(ok) if not ok then error(H.err("invalid_response",200),0) end end
local function text(v,min,max)
  return type(v)=="string" and #v>=min and #v<=max and J.utf8(v) and not v:find("%z")
end
local function uint(v,min,max) return type(v)=="number" and v%1==0 and v>=min and v<=max end
local function object(v) return J.is_object(v) end
local function fields(v,allowed)
  check(object(v),"expected options table")
  for k in pairs(v) do check(allowed[k],"unsupported option") end
end
local function native_id(v)
  return text(v,3,22) and v:match("^s%-[1-9]%d*$")~=nil
end
local function one(v)
  contract(J.is_array(v) and #v==1 and object(v[1])); return v[1]
end
local function normal_usage(v)
  return object(v) and uint(v.prompt_tokens,0,9007199254740991)
    and uint(v.completion_tokens,0,9007199254740991)
    and v.total_tokens==v.prompt_tokens+v.completion_tokens
end
local function named_usage(v)
  return object(v) and uint(v.prompt_tokens,1,9007199254740991)
    and uint(v.completion_tokens,0,512)
    and uint(v.reused_prefix_tokens,0,v.prompt_tokens)
    and uint(v.prefilled_suffix_tokens,1,v.prompt_tokens)
    and v.prompt_tokens==v.reused_prefix_tokens+v.prefilled_suffix_tokens
end
local function finite_nonnegative(v)
  return type(v)=="number" and v>=0 and v<math.huge
end
local function native_chat_header(r,model)
  return object(r) and r.object=="chat.completion" and text(r.id,1,128) and r.model==model
    and uint(r.created,0,9007199254740991) and normal_usage(r.usage) and object(r.ns_stats)
    and uint(r.ns_stats.peak_vram_bytes,0,9007199254740991) and finite_nonnegative(r.ns_stats.ttft_ms)
    and finite_nonnegative(r.ns_stats.prefill_tok_per_sec) and finite_nonnegative(r.ns_stats.decode_tok_per_sec)
end
local function native_finish(v) return v=="stop" or v=="length" or v=="cancelled" end
local function named_path(sid,suffix)
  check(native_id(sid),"invalid named session ID"); return "/v1/sessions/"..sid..(suffix or "")
end
local function dispatch(self,method,path,body,consumer)
  local cfg=configs[self]; check(cfg~=nil,"invalid SDK client")
  return H.request(cfg,method,path,body and J.encode(body) or nil,consumer)
end
local function callback(fn,chunk,event)
  if chunk=="" then return end
  local ok,value=pcall(fn,chunk,event)
  if not ok then error(H.err("stream_callback_failed",200),0) end
  if value==false then error(H.err("client_aborted",200),0) end
end
function M.new(opts)
  if opts==nil then opts={} end
  fields(opts,{port=true,timeout_ms=true,api_key=true})
  local port=opts.port
  local timeout=opts.timeout_ms
  if port==nil then port=8080 end
  if timeout==nil then timeout=30000 end
  check(uint(port,1,65535),"port must be 1..65535")
  check(uint(timeout,1,120000),"timeout_ms must be 1..120000")
  local key=opts.api_key
  check(key==nil or (type(key)=="string" and #key>=1 and #key<=1024 and key:match("^[%w%._~%+/%-=]+$")),
        "invalid bearer credential")
  local client=setmetatable({},Client)
  configs[client]={port=port,timeout_ms=timeout,key=key}
  return client
end
function Client:models()
  local r=dispatch(self,"GET","/v1/models")
  contract(object(r) and r.object=="list" and J.is_array(r.data))
  local ids={}
  for _,v in ipairs(r.data) do
    contract(object(v) and v.object=="model" and text(v.id,1,1024) and not ids[v.id])
    ids[v.id]=true
  end
  return r.data
end
function Client:status()
  local r=dispatch(self,"GET","/health")
  contract(object(r) and r.runtime=="neural_systems" and type(r.model_loaded)=="boolean"
    and type(r.backend)=="string" and uint(r.active_model_sessions,0,16)
    and uint(r.model_loads_total,0,9007199254740991))
  return r
end
local function tokenizer_options(opts,decode)
  if opts==nil then opts={} end
  fields(opts,decode and {model=true,skip_special=true} or {model=true})
  check(opts.model==nil or (text(opts.model,1,1024) and opts.model:match("%S")),"invalid model alias")
  check(not decode or opts.skip_special==nil or type(opts.skip_special)=="boolean","invalid skip_special")
  return opts
end
local function tokenizer_result(r,opts,kind,keys)
  contract(object(r) and r.object==kind and text(r.model,1,1024) and r.model:match("%S")
    and (opts.model==nil or r.model==opts.model))
  for k in pairs(r) do contract(keys[k]) end
end
function Client:tokenize(source,opts)
  check(type(source)=="string" and #source>=1 and #source<=16384 and J.utf8(source),"invalid tokenizer text")
  opts=tokenizer_options(opts,false)
  local r=dispatch(self,"POST","/v1/tokenize",{text=source,model=opts.model})
  tokenizer_result(r,opts,"ns.tokens",{object=true,model=true,count=true,ids=true})
  contract(J.is_array(r.ids) and #r.ids<=4096 and r.count==#r.ids)
  for _,id in ipairs(r.ids) do contract(uint(id,0,4294967295)) end
  return r
end
function Client:detokenize(ids,opts)
  opts=tokenizer_options(opts,true)
  check((object(ids) or J.is_array(ids)) and #ids>=1 and #ids<=4096,"invalid token ID array")
  local n=0
  for k,v in pairs(ids) do check(uint(k,1,#ids) and uint(v,0,4294967295),"invalid token ID"); n=n+1 end
  check(n==#ids,"sparse token ID array")
  local copy=J.array({}); for i=1,n do copy[i]=ids[i] end
  local r=dispatch(self,"POST","/v1/detokenize",{ids=copy,model=opts.model,skip_special=opts.skip_special or false})
  tokenizer_result(r,opts,"ns.text",{object=true,model=true,count=true,text=true})
  contract(r.count==n and type(r.text)=="string" and #r.text<=65536 and J.utf8(r.text))
  return r
end
local function generation(model,opts,stream)
  check(text(model,1,1024),"model identifier required")
  if opts==nil then opts={} end
  fields(opts,{max_tokens=true,temperature=true})
  local n=opts.max_tokens
  if n==nil then n=32 end
  local t=opts.temperature
  if t==nil then t=0 end
  check(uint(n,1,1024),"max_tokens must be 1..1024")
  check(type(t)=="number" and t>=0 and t<=2,"temperature must be finite 0..2")
  return {model=model,max_tokens=n,temperature=t,stream=stream}
end
local function messages(v)
  check(type(v)=="table" and #v>=1 and #v<=64,"1..64 messages required")
  local r,total,count=J.array({}),0,0
  for k in pairs(v) do check(uint(k,1,#v),"invalid message array"); count=count+1 end
  check(count==#v,"sparse messages")
  for i=1,#v do
    local m=v[i]; fields(m,{role=true,content=true})
    check(m.role=="system" or m.role=="user" or m.role=="assistant","unsupported message role")
    check(text(m.content,0,65536),"invalid message text")
    total=total+#m.content; check(total<=65536,"message byte budget exceeded")
    r[i]={role=m.role,content=m.content}
  end
  return r
end
local function stateless_result(r,chat)
  contract(object(r) and r.object==(chat and "chat.completion" or "text_completion")
    and text(r.id,1,1024) and text(r.model,1,1024) and normal_usage(r.usage))
  local c=one(r.choices); contract(c.index==0 and native_finish(c.finish_reason))
  if chat then
    contract(object(c.message) and c.message.role=="assistant" and text(c.message.content,0,1024*1024))
  else contract(text(c.text,0,1024*1024)) end
  return r
end
function Client:chat(model,history,opts)
  local body=generation(model,opts,false); body.messages=messages(history)
  return stateless_result(dispatch(self,"POST","/v1/chat/completions",body),true)
end
function Client:chat_structured(model,history,format,opts)
  local body=generation(model,opts,false); body.messages=messages(history)
  local normalized=S.format(format); body.response_format=normalized
  local r=stateless_result(dispatch(self,"POST","/v1/chat/completions",body),true)
  contract(native_chat_header(r,model) and r.choices[1].finish_reason~="cancelled")
  local ok,value=pcall(S.value,r.choices[1].message.content,normalized)
  contract(ok)
  return {completion=r,value=value}
end
function Client:propose_tool(model,history,definitions,choice,opts)
  local body=generation(model,opts,false); body.messages=messages(history)
  check(body.messages[#body.messages].role=="user","final user message required")
  local tools=S.tools(definitions); body.tools=tools; body.parallel_tool_calls=false
  if choice==nil then choice="required" end
  if choice~="required" then
    fields(choice,{type=true,["function"]=true}); fields(choice["function"],{name=true})
    check(choice.type=="function","invalid forced tool choice")
    local name=choice["function"].name
    local seen=false; for _,t in ipairs(tools) do if t["function"].name==name then seen=true end end
    check(seen,"unknown forced tool name")
  end
  body.tool_choice=choice
  local r=dispatch(self,"POST","/v1/chat/completions",body)
  contract(native_chat_header(r,model))
  local c=one(r.choices); contract(c.index==0 and c.finish_reason=="tool_calls")
  local ok,call,args=pcall(S.tool_message,c.message,tools,"call_"..r.id)
  contract(ok)
  if choice~="required" then contract(call["function"].name==choice["function"].name) end
  return {completion=r,call=call,arguments=args}
end
function Client:continue_tool(model,history,definitions,message,result,opts)
  local body=generation(model,opts,false); body.messages=messages(history)
  check(body.messages[#body.messages].role=="user" and #body.messages<=62 and text(result,0,16384),"invalid caller tool result or transcript")
  body.tools=S.tools(definitions); body.parallel_tool_calls=false; body.tool_choice="none"
  local call=S.tool_message(message,body.tools)
  body.messages[#body.messages+1]={role="assistant",content=J.null,tool_calls=J.array({call})}
  body.messages[#body.messages+1]={role="tool",tool_call_id=call.id,content=result}
  local r=stateless_result(dispatch(self,"POST","/v1/chat/completions",body),true)
  contract(native_chat_header(r,model))
  return r
end
function Client:generate(model,prompt,opts)
  check(text(prompt,1,65536),"prompt must be nonempty UTF-8")
  local body=generation(model,opts,false); body.prompt=prompt
  return stateless_result(dispatch(self,"POST","/v1/completions",body),false)
end
local function stream_stateless(self,path,body,chat,on_chunk)
  check(type(on_chunk)=="function","stream callback required")
  local identity,model,finish,parts=nil,nil,nil,{}
  dispatch(self,"POST",path,body,function(r)
    contract(object(r) and r.object==(chat and "chat.completion.chunk" or "text_completion")
      and text(r.id,1,1024) and text(r.model,1,1024) and finish==nil)
    identity=identity or r.id; model=model or r.model
    contract(identity==r.id and model==r.model)
    local c=one(r.choices)
    contract(c.index==0 and (c.finish_reason==J.null or native_finish(c.finish_reason)))
    local chunk
    if chat then
      contract(object(c.delta))
      chunk=c.delta.content or ""
      contract(c.delta.role==nil or c.delta.role=="assistant")
    else chunk=c.text end
    contract(text(chunk,0,65536))
    parts[#parts+1]=chunk
    if c.finish_reason~=J.null then finish=c.finish_reason end
    callback(on_chunk,chunk,r)
  end)
  contract(finish~=nil and identity~=nil)
  return {id=identity,model=model,finish_reason=finish,text=table.concat(parts)}
end
function Client:stream_chat(model,history,opts,on_chunk)
  local body=generation(model,opts,true); body.messages=messages(history)
  return stream_stateless(self,"/v1/chat/completions",body,true,on_chunk)
end
function Client:stream_generate(model,prompt,opts,on_chunk)
  check(text(prompt,1,65536),"prompt must be nonempty UTF-8")
  local body=generation(model,opts,true); body.prompt=prompt
  return stream_stateless(self,"/v1/completions",body,false,on_chunk)
end
function Client:create_session()
  local r=dispatch(self,"POST","/v1/sessions",{})
  contract(object(r) and r.object=="session" and native_id(r.id)); return r.id
end
function Client:sessions()
  local r=dispatch(self,"GET","/v1/sessions")
  contract(object(r) and r.object=="list" and J.is_array(r.data))
  local seen={}
  for _,v in ipairs(r.data) do
    contract(object(v) and v.object=="session" and native_id(v.id) and not seen[v.id])
    seen[v.id]=true
  end
  return r.data
end
local function validate_snapshot(r)
  return object(r) and r.format=="ns-session-history-v1" and J.is_array(r.turns)
    and #r.turns<=8
end
function Client:snapshot(sid)
  local r=dispatch(self,"GET",named_path(sid,"/snapshot"))
  contract(validate_snapshot(r))
  local total=0
  for _,t in ipairs(r.turns) do
    contract(object(t) and text(t.user,1,16384) and text(t.assistant,0,131072))
    total=total+#t.user+#t.assistant
  end
  contract(total<=131072)
  return r
end
function Client:restore(snapshot)
  check(validate_snapshot(snapshot),"invalid session snapshot")
  local total=0
  local turns=J.array({})
  for _,t in ipairs(snapshot.turns) do
    fields(t,{user=true,assistant=true})
    check(text(t.user,1,16384) and t.user:match("%S") and text(t.assistant,0,131072),"invalid snapshot turn")
    total=total+#t.user+#t.assistant; check(total<=131072,"snapshot budget exceeded")
    turns[#turns+1]={user=t.user,assistant=t.assistant}
  end
  local r=dispatch(self,"POST","/v1/sessions/restore",{format="ns-session-history-v1",turns=turns})
  contract(object(r) and native_id(r.id) and r.object=="session"); return r.id
end
function Client:close_session(sid)
  local r=dispatch(self,"DELETE",named_path(sid))
  contract(object(r) and r.id==sid and r.deleted==true); return true
end
function Client:cancel_session(sid)
  local r=dispatch(self,"POST",named_path(sid,"/cancel"),{})
  contract(object(r) and r.id==sid and type(r.cancelled)=="boolean")
  -- Acknowledgement of an active request, not synchronous proof of its terminal state.
  return r.cancelled
end
local function turn_body(prompt,opts)
  check(text(prompt,1,16384) and prompt:match("%S"),"invalid named prompt")
  if opts==nil then opts={} end
  fields(opts,{max_tokens=true,reuse_prefix=true})
  local n=opts.max_tokens
  if n==nil then n=64 end
  local reuse=opts.reuse_prefix
  if reuse==nil then reuse=true end
  check(uint(n,1,512) and type(reuse)=="boolean","invalid named token/reuse option")
  return {prompt=prompt,max_tokens=n,reuse_prefix=reuse}
end
local function named_result(r,sid)
  contract(object(r) and r.id==sid and text(r.text,0,1024*1024)
    and uint(r.turns,1,8) and named_usage(r.usage))
  if r.timings~=nil then
    contract(object(r.timings))
    for _,k in ipairs({"prefill_ms","decode_ms","ttft_ms","total_ms"}) do
      contract(finite_nonnegative(r.timings[k]))
    end
  end
  return r
end
function Client:turn(sid,prompt,opts)
  return named_result(dispatch(self,"POST",named_path(sid,"/turn"),turn_body(prompt,opts)),sid)
end
function Client:stream_turn(sid,prompt,opts,on_chunk)
  check(type(on_chunk)=="function","stream callback required")
  local parts,result={},nil
  dispatch(self,"POST",named_path(sid,"/stream"),turn_body(prompt,opts),function(r)
    contract(object(r) and result==nil)
    if r.object=="session.turn.chunk" then
      contract(r.id==sid)
      local c=one(r.choices); contract(object(c.delta) and text(c.delta.content,0,65536))
      local chunk=c.delta.content; parts[#parts+1]=chunk; callback(on_chunk,chunk,r)
    elseif r.object=="session.turn.result" then
      contract(J.is_array(r.choices) and #r.choices==0)
      result=named_result(r.result,sid)
      contract(result.text==table.concat(parts))
    else contract(false) end
  end)
  contract(result~=nil); return result
end
M.null=J.null
M.array=J.array
return M
