-- Run from this directory, or set LUA_PATH to its ?.lua.
local NS=require("neural_systems")
local client=NS.new{port=assert(tonumber(arg[1]),"port required"),timeout_ms=60000}
local models=client:models()
assert(#models>=1,"no local model")
local id=models[1].id
local initial=client:status()
assert(initial.model_loaded and initial.model_loads_total==1 and initial.active_model_sessions==0)
local opts={max_tokens=4,temperature=0}
local messages={{role="user",content="Name a programming language."}}
local chat=client:chat(id,messages,opts)
local generated=client:generate(id,"Rust is",opts)
local parts={}
local streamed=client:stream_chat(id,messages,opts,function(s) parts[#parts+1]=s end)
assert(streamed.text==table.concat(parts) and streamed.text==chat.choices[1].message.content)
parts={}
local streamed_generate=client:stream_generate(id,"Rust is",opts,function(s) parts[#parts+1]=s end)
assert(streamed_generate.text==table.concat(parts) and streamed_generate.text==generated.choices[1].text)
local sid,restored
local ok,err=pcall(function()
  sid=client:create_session()
  assert(#client:sessions()==1)
  local first=client:turn(sid,"Remember the name MAPLE.",{max_tokens=4})
  local snap=client:snapshot(sid)
  assert(#snap.turns==1 and snap.turns[1].assistant==first.text)
  local parts={}
  local second=client:stream_turn(sid,"Continue.",{max_tokens=4},function(s) parts[#parts+1]=s end)
  assert(second.text==table.concat(parts) and second.turns==2)
  assert(client:cancel_session(sid)==false,"idle cancellation should be false")
  local export=client:snapshot(sid)
  assert(#export.turns==2 and export.turns[2].assistant==second.text)
  assert(client:close_session(sid)); sid=nil
  restored=client:restore(export)
  local third=client:turn(restored,"What was the name?",{max_tokens=4,reuse_prefix=false})
  assert(third.turns==3 and third.usage.reused_prefix_tokens==0)
  assert(client:close_session(restored)); restored=nil
  print("native named SDK: turns=3 restore=1 matched_sse_text=true idle_cancel=false")
end)
if sid then pcall(client.close_session,client,sid) end
if restored then pcall(client.close_session,client,restored) end
if not ok then error(err,0) end
local health=client:status()
assert(health.model_loads_total==1 and health.active_model_sessions==0 and #client:sessions()==0)
print("native LuaJIT SDK PASS model list/status, chat/generate JSON and SSE, named lifecycle, exact stream text, explicit restore, no leaked leases")
print("completion tokens",chat.usage.completion_tokens,generated.usage.completion_tokens,"rss",health.rss_bytes)
