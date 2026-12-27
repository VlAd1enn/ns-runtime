-- Exactly the bounded strict native schema subset, with safe Lua integers.
local J=require("ns_json")
local M={}
local function check(ok) if not ok then error("invalid bounded structured JSON contract",0) end end
local function text(v,min,max) return type(v)=="string" and #v>=min and #v<=max and J.utf8(v) end
local function integer(v) return type(v)=="number" and v%1==0 and math.abs(v)<=9007199254740991 end
local function fields(v,keys)
  check(J.is_object(v))
  for k in pairs(v) do check(keys[k]) end
end
local function array(v,maximum)
  check(J.is_array(v) or J.is_object(v)); check(#v<=maximum)
  local n=0
  for k in pairs(v) do check(integer(k) and k>=1 and k<=#v); n=n+1 end
  check(n==#v)
  return #v
end
local function scalar(kind,v)
  if kind=="string" then return text(v,0,32768)
  elseif kind=="integer" then return integer(v)
  elseif kind=="boolean" then return type(v)=="boolean"
  elseif kind=="null" then return v==J.null end
  return false
end
function M.format(v)
  check(J.is_object(v))
  if v.type=="json_object" then fields(v,{type=true}); return {type="json_object"} end
  fields(v,{type=true,json_schema=true}); check(v.type=="json_schema")
  local f=v.json_schema
  fields(f,{name=true,strict=true,schema=true})
  check(text(f.name,1,64) and f.name:match("^[A-Za-z0-9_%-]+$") and f.strict==true)
  local nodes=0
  local function schema(s,depth)
    nodes=nodes+1; check(nodes<=64 and depth<=8 and J.is_object(s))
    local kind=s.type
    if kind=="object" then
      fields(s,{type=true,properties=true,required=true,additionalProperties=true})
      check(s.additionalProperties==false and J.is_object(s.properties))
      local length=array(s.required,16)
      local names,properties,count=J.array({}),{},0
      for k,node in pairs(s.properties) do
        count=count+1; check(count<=16 and text(k,0,128))
        names[#names+1]=k; properties[k]=schema(node,depth+1)
      end
      check(count==length)
      local seen={}
      for _,k in ipairs(s.required) do
        check(type(k)=="string" and properties[k]~=nil and not seen[k]); seen[k]=true
      end
      table.sort(names)
      return {type=kind,properties=properties,required=names,additionalProperties=false}
    elseif kind=="array" then
      fields(s,{type=true,items=true}); return {type=kind,items=schema(s.items,depth+1)}
    end
    check(kind=="string" or kind=="integer" or kind=="boolean" or kind=="null")
    fields(s,{type=true,enum=true})
    if s.enum==nil then return {type=kind} end
    check(array(s.enum,16)>0)
    local members,seen=J.array({}),{}
    for _,member in ipairs(s.enum) do
      check(scalar(kind,member) and (type(member)~="string" or #member<=256) and not seen[member])
      seen[member]=true; members[#members+1]=member
    end
    return {type=kind,enum=members}
  end
  local root=schema(f.schema,1); check(root.type=="object")
  return {type="json_schema",json_schema={name=f.name,strict=true,schema=root}}
end
function M.value(source,format)
  check(text(source,1,32768))
  local v=J.decode(source,true)
  local count=0
  local function bounded(x,depth)
    count=count+1; check(depth<=9 and count<=4096)
    if J.is_array(x) then
      check(#x<=256); for _,y in ipairs(x) do bounded(y,depth+1) end
    elseif J.is_object(x) then
      local n=0
      for k,y in pairs(x) do n=n+1; check(n<=64 and text(k,0,128)); bounded(y,depth+1) end
    end
  end
  local function accepts(x,s)
    if s.type=="object" then
      if not J.is_object(x) then return false end
      local n=0; for _ in pairs(x) do n=n+1 end
      if n~=#s.required then return false end
      for _,k in ipairs(s.required) do if x[k]==nil or not accepts(x[k],s.properties[k]) then return false end end
      return true
    elseif s.type=="array" then
      if not J.is_array(x) then return false end
      for _,y in ipairs(x) do if not accepts(y,s.items) then return false end end
      return true
    end
    if not scalar(s.type,x) then return false end
    if s.enum==nil then return true end
    for _,y in ipairs(s.enum) do if x==y then return true end end
    return false
  end
  check(J.is_object(v)); bounded(v,1)
  if format.type=="json_schema" then check(accepts(v,format.json_schema.schema)) end
  return v
end
function M.tools(definitions)
  check(array(definitions,8)>=1)
  local result,seen=J.array({}),{}
  for _,t in ipairs(definitions) do
    fields(t,{type=true,["function"]=true}); check(t.type=="function")
    local f=t["function"]
    fields(f,{name=true,strict=true,parameters=true})
    local normalized=M.format{type="json_schema",json_schema={name=f.name,strict=f.strict,schema=f.parameters}}
    check(not seen[f.name]); seen[f.name]=true
    result[#result+1]={type="function",["function"]={name=f.name,strict=true,parameters=normalized.json_schema.schema}}
  end
  return result
end
function M.tool_message(message,tools,expected_id)
  fields(message,{role=true,content=true,tool_calls=true})
  check(message.role=="assistant" and message.content==J.null and array(message.tool_calls,1)==1)
  local call=message.tool_calls[1]
  fields(call,{id=true,type=true,["function"]=true})
  check(text(call.id,1,128) and call.id:match("^call_ns%-%d+%-[1-9]%d*$") and
    (expected_id==nil or expected_id==call.id) and call.type=="function")
  local secs,seq=call.id:match("^call_ns%-(%d+)%-([1-9]%d*)$")
  local function u64(v) return #v<20 or (#v==20 and v<="18446744073709551615") end
  check((secs=="0" or secs:sub(1,1)~="0") and u64(secs) and u64(seq))
  local f=call["function"]
  fields(f,{name=true,arguments=true}); check(text(f.arguments,1,16384))
  local selected
  for _,t in ipairs(tools) do if t["function"].name==f.name then selected=t["function"] end end
  check(selected~=nil)
  local arguments=M.value(f.arguments,{type="json_schema",json_schema={schema=selected.parameters}})
  return call,arguments
end
return M
