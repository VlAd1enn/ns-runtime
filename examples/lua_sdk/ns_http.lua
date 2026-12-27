-- LuaJIT libcurl transport. No shell, subprocess, DNS, redirects or proxies.
local ffi = require("ffi")
local jit = require("jit")
local json = require("ns_json")
assert(ffi.os=="Linux", "this transport currently requires Linux LuaJIT and system libcurl.so.4")
local curl = ffi.load("libcurl.so.4")
ffi.cdef[[
typedef void NS_CURL;
struct ns_curl_slist { char *data; struct ns_curl_slist *next; };
struct ns_curl_option { const char *name; int id; int type; unsigned flags; };
typedef size_t (*ns_curl_callback)(char *, size_t, size_t, void *);
int curl_global_init(long flags);
NS_CURL *curl_easy_init(void);
void curl_easy_cleanup(NS_CURL *);
const struct ns_curl_option *curl_easy_option_by_name(const char *);
int curl_easy_setopt(NS_CURL *, int, ...);
int curl_easy_perform(NS_CURL *);
struct ns_curl_slist *curl_slist_append(struct ns_curl_slist *, const char *);
void curl_slist_free_all(struct ns_curl_slist *);
]]
-- In-process libcurl may also be used by other modules. Initialize once for
-- this module; never globally tear down another client's library state.
assert(curl.curl_global_init(3)==0, "libcurl initialization failed")
local H = {}
local MAX_BODY, MAX_HEADER, MAX_EVENT, MAX_REQUEST=1024*1024,16384,65536,65536
local err_mt={__tostring=function(e) return "Neural Systems "..e.kind..(e.status and (" (HTTP "..e.status..")") or "") end}
function H.err(kind,status,code)
  return setmetatable({kind=kind,status=status,code=code},err_mt)
end
local function fail(kind,status,code) error(H.err(kind,status,code),0) end
local function safe_code(x,key)
  if type(x)=="string" and #x<=128 and x:match("^[%w_%.%-]+$") and not (key and x:find(key,1,true)) then return x end
end
local function decode(s,status,integral,key)
  local ok,v=pcall(json.decode,s,integral)
  if not ok then fail("invalid_json",status) end
  if json.is_object(v) and v.error~=nil then
    fail("server_error",status,json.is_object(v.error) and safe_code(v.error.code,key) or nil)
  end
  return v
end
local ids={}
local function opt(handle,name,value)
  if not ids[name] then
    local entry=curl.curl_easy_option_by_name(name)
    if entry==nil then fail("unsupported_libcurl_option") end
    ids[name]=tonumber(entry.id)
  end
  if curl.curl_easy_setopt(handle,ids[name],value)~=0 then fail("curl_option_failed") end
end
local function lng(v) return ffi.cast("long",v) end
local function str(v) return ffi.cast("const char *",v) end

-- Incremental event framing, bounded across arbitrary write fragmentation.
-- Native endpoint sends one data line per event. Multi-line data is accepted
-- according to SSE newline joining; every payload must still be valid JSON.
local function parser(status,consumer,key)
  local pending, parts, bytes, done="",{},0,false
  local function line(s)
    if s:sub(-1)=="\r" then s=s:sub(1,-2) end
    if s=="" then
      if #parts==0 then return end
      if done then fail("sse_after_done",status) end
      local payload=table.concat(parts,"\n"); parts={}; bytes=0
      if payload=="[DONE]" then done=true; return end
      local event=decode(payload,status,false,key)
      consumer(event)
    elseif s:sub(1,1)==":" then return
    else
      if done or s:sub(1,5)~="data:" then fail("invalid_sse_frame",status) end
      local value=s:sub(6); if value:sub(1,1)==" " then value=value:sub(2) end
      bytes=bytes+#value+1
      if bytes>MAX_EVENT then fail("sse_event_limit",status) end
      parts[#parts+1]=value
    end
  end
  return {
    feed=function(chunk)
      pending=pending..chunk
      while true do
        local nl=pending:find("\n",1,true); if not nl then break end
        if nl-1>MAX_EVENT then fail("sse_line_limit",status) end
        line(pending:sub(1,nl-1)); pending=pending:sub(nl+1)
      end
      if #pending>MAX_EVENT then fail("sse_line_limit",status) end
    end,
    finish=function()
      if #pending~=0 or #parts~=0 or not done then fail("sse_incomplete",status) end
    end
  }
end

-- Enforce exact allowed routes even if someone imports this transport
-- directly. The SDK cannot invoke arbitrary native workflow or admin tools.
local function allowed_route(method,path)
  if type(path)~="string" then return false end
  if method=="GET" and (path=="/health" or path=="/v1/models" or path=="/v1/sessions") then return true end
  if method=="POST" and (path=="/v1/chat/completions" or path=="/v1/completions"
      or path=="/v1/sessions" or path=="/v1/sessions/restore" or path=="/v1/tokenize" or path=="/v1/detokenize") then return true end
  local sid,tail=path:match("^/v1/sessions/(s%-[1-9]%d*)(.*)$")
  if not sid or #sid>22 then return false end
  if method=="GET" then return tail=="/snapshot"
  elseif method=="DELETE" then return tail==""
  elseif method=="POST" then return tail=="/turn" or tail=="/stream" or tail=="/cancel"
  end
  return false
end

-- request accepts only SDK-generated fixed method/path and validated numeric
-- port. No caller-supplied URL, proxy, headers, file path or curl flags.
function H.request(config,method,path,body,consumer)
  assert(allowed_route(method,path),"route outside local SDK contract")
  assert(type(config.port)=="number" and config.port%1==0 and config.port>=1 and config.port<=65535)
  assert(type(config.timeout_ms)=="number" and config.timeout_ms%1==0 and config.timeout_ms>=1 and config.timeout_ms<=120000)
  local tokenizer=path=="/v1/tokenize" or path=="/v1/detokenize"
  if body~=nil and (type(body)~="string" or #body>(tokenizer and 131072 or MAX_REQUEST)) then fail("request_limit") end
  if config.key~=nil and (type(config.key)~="string" or #config.key>1024
      or not config.key:match("^[%w%._~%+/%-=]+$")) then fail("invalid_bearer") end
  local handle=curl.curl_easy_init()
  if handle==nil then fail("curl_init_failed") end
  local head=ffi.cast("struct ns_curl_slist *",nil)
  local write_cb,header_cb
  local status,mime,complete,total,header_total,callback_error
  complete,total,header_total=false,0,0
  local chunks,sse={},nil
  local function header(data)
    header_total=header_total+#data
    if header_total>MAX_HEADER then fail("header_limit",status) end
    local st=data:match("^HTTP/1%.[01] (%d%d%d) ")
    if st then status=tonumber(st); mime=nil; complete=false; return end
    if data=="\r\n" then
      if not status then fail("invalid_http_status") end
      complete=true; return
    end
    local k,v=data:match("^([%w_%-]+):%s*(.-)\r\n$")
    if not k then fail("invalid_http_header",status) end
    if k:lower()=="content-type" then
      if mime then fail("duplicate_content_type",status) end
      mime=(v:match("^([^;]+)") or ""):lower():gsub("%s+$","")
    end
  end
  local function write(data)
    total=total+#data
    if total>MAX_BODY then fail("response_limit",status) end
    if not complete or not status then fail("invalid_http_response",status) end
    if consumer and status>=200 and status<300 then
      if mime~="text/event-stream" then fail("unexpected_content_type",status) end
      if not sse then sse=parser(status,consumer,config.key) end
      sse.feed(data)
    else chunks[#chunks+1]=data end
  end
  local function callback(fn)
    return ffi.cast("ns_curl_callback",function(ptr,sz,num,_)
      local n=tonumber(sz)*tonumber(num)
      if n>MAX_BODY then callback_error=H.err("response_limit",status); return 0 end
      local ok,e=pcall(function() fn(ffi.string(ptr,n)) end)
      if not ok then callback_error=e; return 0 end
      return n
    end)
  end
  local function add_header(value)
    local added=curl.curl_slist_append(head,value)
    if added==nil then fail("curl_header_allocation_failed") end
    head=added
  end
  -- Keep URL and body Lua strings live throughout C calls; POSTFIELDS does
  -- not copy its input. libcurl copies URL, proxy and custom request options.
  local url="http://127.0.0.1:"..config.port..path
  local ok,result=pcall(function()
    write_cb,header_cb=callback(write),callback(header)
    opt(handle,"URL",str(url))
    opt(handle,"PROTOCOLS_STR",str("http"))
    opt(handle,"PROXY",str(""))
    opt(handle,"NOPROXY",str("*"))
    opt(handle,"FOLLOWLOCATION",lng(0))
    opt(handle,"HTTP_VERSION",lng(2)) -- CURL_HTTP_VERSION_1_1
    opt(handle,"NOSIGNAL",lng(1))
    opt(handle,"TIMEOUT_MS",lng(config.timeout_ms))
    opt(handle,"CONNECTTIMEOUT_MS",lng(math.min(config.timeout_ms,5000)))
    opt(handle,"MAXFILESIZE",lng(MAX_BODY))
    opt(handle,"CUSTOMREQUEST",str(method))
    opt(handle,"WRITEFUNCTION",write_cb)
    opt(handle,"HEADERFUNCTION",header_cb)
    add_header("Connection: close")
    add_header("Accept: "..(consumer and "text/event-stream" or "application/json"))
    if config.key then add_header("Authorization: Bearer "..config.key) end
    if body~=nil then
      add_header("Content-Type: application/json")
      add_header("Expect:")
      opt(handle,"POSTFIELDSIZE",lng(#body))
      opt(handle,"POSTFIELDS",str(body))
    end
    opt(handle,"HTTPHEADER",head)
    local code=curl.curl_easy_perform(handle)
    if callback_error then error(callback_error,0) end
    if code~=0 then fail(code==28 and "timeout" or "transport_error",status) end
    if not status or not complete then fail("invalid_http_response") end
    if status<200 or status>=300 then
      local raw=table.concat(chunks)
      local parsed,v=pcall(json.decode,raw)
      local code_string=parsed and json.is_object(v) and json.is_object(v.error) and safe_code(v.error.code,config.key) or nil
      fail("http_error",status,code_string)
    end
    if consumer then
      if not sse then fail("sse_incomplete",status) end
      sse.finish()
      return true
    end
    if mime~="application/json" then fail("unexpected_content_type",status) end
    return decode(table.concat(chunks),status,tokenizer,config.key)
  end)
  curl.curl_easy_cleanup(handle)
  if head~=nil then curl.curl_slist_free_all(head) end
  if write_cb then write_cb:free() end
  if header_cb then header_cb:free() end
  if not ok then error(result,0) end
  return result
end
-- Do not JIT-compile the FFI call which re-enters Lua via write callbacks.
jit.off(H.request,true)
return H
