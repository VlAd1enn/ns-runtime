-- Bounded UTF-8 JSON for the standalone local SDK. No load/eval.
local J = {}
local array_mt = {}
J.null = setmetatable({}, {__tostring=function() return "null" end})
local LIMIT, DEPTH, NODES = 1024*1024, 32, 32768
local function fail() error("invalid or oversized JSON", 0) end
function J.array(t)
  assert(type(t)=="table", "array table required")
  return setmetatable(t, array_mt)
end
function J.is_array(t) return type(t)=="table" and getmetatable(t)==array_mt end
function J.is_object(t) return type(t)=="table" and getmetatable(t)==nil end
function J.utf8(s)
  if type(s)~="string" then return false end
  local i,n=1,#s
  while i<=n do
    local b=s:byte(i)
    if b<128 then i=i+1
    else
      local count, cp, min
      if b>=194 and b<=223 then count,cp,min=1,b-192,128
      elseif b>=224 and b<=239 then count,cp,min=2,b-224,2048
      elseif b>=240 and b<=244 then count,cp,min=3,b-240,65536
      else return false end
      if i+count>n then return false end
      for k=1,count do
        local c=s:byte(i+k)
        if c<128 or c>191 then return false end
        cp=cp*64+c-128
      end
      if cp<min or cp>1114111 or (cp>=55296 and cp<=57343) then return false end
      i=i+count+1
    end
  end
  return true
end
local function codepoint(c)
  if c<128 then return string.char(c)
  elseif c<2048 then return string.char(192+math.floor(c/64),128+c%64)
  elseif c<65536 then return string.char(224+math.floor(c/4096),128+math.floor(c/64)%64,128+c%64)
  else return string.char(240+math.floor(c/262144),128+math.floor(c/4096)%64,128+math.floor(c/64)%64,128+c%64) end
end
local escapes={['"']='"',['\\']='\\',['/']='/',b='\b',f='\f',n='\n',r='\r',t='\t'}
local function finite(n) return n==n and n~=math.huge and n~=-math.huge end
function J.decode(s, integral)
  if type(s)~="string" or #s>LIMIT then fail() end
  local i,n,nodes=1,#s,0
  local function ws()
    while i<=n and (s:byte(i)==32 or s:byte(i)==9 or s:byte(i)==10 or s:byte(i)==13) do i=i+1 end
  end
  local function hex4()
    local h=s:sub(i,i+3)
    if #h~=4 or h:find("[^0-9a-fA-F]") then fail() end
    i=i+4; return tonumber(h,16)
  end
  local function quoted()
    if s:sub(i,i)~='"' then fail() end
    i=i+1
    local pieces, start={},i
    while i<=n do
      local b=s:byte(i)
      if b==34 then
        pieces[#pieces+1]=s:sub(start,i-1); i=i+1
        local r=table.concat(pieces); if not J.utf8(r) then fail() end
        return r
      elseif b==92 then
        pieces[#pieces+1]=s:sub(start,i-1); i=i+1
        local e=s:sub(i,i); i=i+1
        if e=="u" then
          local cp=hex4()
          if cp>=55296 and cp<=56319 then
            if s:sub(i,i+1)~="\\u" then fail() end
            i=i+2; local low=hex4()
            if low<56320 or low>57343 then fail() end
            cp=65536+(cp-55296)*1024+low-56320
          elseif cp>=56320 and cp<=57343 then fail() end
          pieces[#pieces+1]=codepoint(cp)
        elseif escapes[e]~=nil then pieces[#pieces+1]=escapes[e]
        else fail() end
        start=i
      elseif b<32 then fail()
      else i=i+1 end
    end
    fail()
  end
  local function digit()
    local c=s:byte(i); return c and c>=48 and c<=57
  end
  local function number()
    local start=i
    if s:sub(i,i)=="-" then i=i+1 end
    if not digit() then fail() end
    if s:sub(i,i)=="0" then i=i+1; if digit() then fail() end
    else while digit() do i=i+1 end end
    if s:sub(i,i)=="." then i=i+1; if not digit() then fail() end; while digit() do i=i+1 end end
    local e=s:sub(i,i)
    if e=="e" or e=="E" then
      i=i+1; local sign=s:sub(i,i)
      if sign=="+" or sign=="-" then i=i+1 end
      if not digit() then fail() end; while digit() do i=i+1 end
    end
    local token=s:sub(start,i-1)
    if integral and token:find("[%.eE]") then fail() end
    local v=tonumber(token)
    if not v or not finite(v) or math.abs(v)>9007199254740991 then fail() end
    return v
  end
  local function value(depth)
    nodes=nodes+1; if depth>DEPTH or nodes>NODES then fail() end
    ws(); local c=s:sub(i,i)
    if c=='"' then return quoted()
    elseif c=="{" or c=="[" then
      local obj=c=="{"
      local result=obj and {} or J.array({})
      local end_char=obj and "}" or "]"
      i=i+1; ws()
      if s:sub(i,i)==end_char then i=i+1; return result end
      while true do
        if obj then
          ws(); local k=quoted(); ws()
          if s:sub(i,i)~=":" or rawget(result,k)~=nil then fail() end
          i=i+1; result[k]=value(depth+1)
        else result[#result+1]=value(depth+1) end
        ws(); local sep=s:sub(i,i); i=i+1
        if sep==end_char then return result end
        if sep~="," then fail() end
      end
    elseif s:sub(i,i+3)=="true" then i=i+4; return true
    elseif s:sub(i,i+4)=="false" then i=i+5; return false
    elseif s:sub(i,i+3)=="null" then i=i+4; return J.null
    elseif c=="-" or digit() then return number()
    else fail() end
  end
  local result=value(1); ws(); if i~=n+1 then fail() end
  return result
end
local function encode_string(s)
  if not J.utf8(s) then fail() end
  return '"'..s:gsub('[%z\1-\31\\"]',function(c)
    if c=='"' or c=='\\' then return '\\'..c end
    return string.format("\\u%04x",c:byte())
  end)..'"'
end
function J.encode(data)
  local out,total,seen,nodes={},0,{},0
  local function emit(s)
    total=total+#s; if total>LIMIT then fail() end; out[#out+1]=s
  end
  local function val(v,depth)
    nodes=nodes+1; if depth>DEPTH or nodes>NODES then fail() end
    local t=type(v)
    if v==J.null then emit("null")
    elseif t=="string" then emit(encode_string(v))
    elseif t=="boolean" then emit(tostring(v))
    elseif t=="number" and finite(v) and math.abs(v)<=9007199254740991 then
      emit(string.format("%.17g",v))
    elseif (J.is_object(v) or J.is_array(v)) and not seen[v] then
      seen[v]=true
      if J.is_array(v) then
        local n,count=#v,0
        for k in pairs(v) do
          if type(k)~="number" or k%1~=0 or k<1 or k>n then fail() end
          count=count+1
        end
        if count~=n then fail() end
        emit("["); for i=1,n do if i>1 then emit(",") end; val(v[i],depth+1) end; emit("]")
      else
        local keys={} ; for k in pairs(v) do if type(k)~="string" then fail() end; keys[#keys+1]=k end
        table.sort(keys); emit("{")
        for i,k in ipairs(keys) do
          if i>1 then emit(",") end; emit(encode_string(k)); emit(":"); val(v[k],depth+1)
        end
        emit("}")
      end
      seen[v]=nil
    else fail() end
  end
  val(data,1); return table.concat(out)
end
return J
