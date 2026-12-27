local M = {}
local api, fn = vim.api, vim.fn
local serial, pending = 0, nil
local offers = {}
local ghost_ns = api.nvim_create_namespace("NeuralSystemsInlinePreview")
local instructions = {
  ask = "Answer the question concisely.",
  chat = "Respond in a concise engineering conversation.",
  explain = "Explain the selected code.",
  fix = "Suggest a patch as text only. Do not execute anything.",
  optimize = "Suggest measured, correctness-preserving optimizations as text.",
  refactor = "Suggest a behavior-preserving refactoring as a textual patch.",
  test = "Suggest tests as text only; do not run them.",
  debug = "Explain the probable diagnostic cause and a possible textual patch.",
  review = "Review the supplied code or diff and identify concrete issues.",
  document = "Suggest documentation for the code as text only.",
}
local helper
local replacement_instructions = {
  fix = "Correct the selected code.",
  refactor = "Refactor the selected code without changing behavior.",
}

local function warn(message)
  vim.notify("Neural Systems: " .. message, vim.log.levels.WARN)
end

local function source_ok(origin)
  return api.nvim_buf_is_valid(origin.buf)
    and api.nvim_buf_get_changedtick(origin.buf) == origin.tick
end

local function render(state, text)
  if not api.nvim_buf_is_valid(state.preview) then return end
  api.nvim_buf_set_option(state.preview, "modifiable", true)
  api.nvim_buf_set_lines(state.preview, 0, -1, false,
    vim.split(text == "" and "Waiting for local Neural Systems..." or text, "\n", { plain = true }))
  api.nvim_buf_set_option(state.preview, "modified", false)
  api.nvim_buf_set_option(state.preview, "modifiable", false)
end

local function discard_offer(preview)
  local offer = offers[preview]
  if offer and offer.mark and api.nvim_buf_is_valid(offer.origin.buf) then
    pcall(api.nvim_buf_del_extmark, offer.origin.buf, ghost_ns, offer.mark)
  end
  offers[preview] = nil
end

-- Treat both arguments as whole editor lines, not as filesystem paths or
-- patches. In particular, never invoke 'diffexpr', an external diff, or Ex.
local function replacement_diff(selection, replacement)
  local after = replacement:sub(-1) == "\n" and replacement or replacement .. "\n"
  local compare = (vim.text and vim.text.diff) or vim.diff
  local patch = compare(selection.text .. "\n", after, { result_type = "unified", ctxlen = 3 })
  if patch == "" then return "No line changes in the selected range." end
  return ("--- a/selection\t(source lines %d-%d)\n+++ b/selection\t(proposed only)\n"):format(
    selection.first, selection.last) .. patch:gsub("\n$", "")
end

local function cancel(message)
  serial = serial + 1
  for preview, _ in pairs(offers) do discard_offer(preview) end
  local old = pending
  pending = nil
  if old then
    if message then render(old, message) end
    if old.job and old.job > 0 then pcall(fn.jobstop, old.job) end
  end
end

local function close_preview(win)
  if api.nvim_win_is_valid(win) then api.nvim_win_close(win, true) end
end

local function accept()
  local preview = api.nvim_get_current_buf()
  local offer = offers[preview]
  if not offer or offer.id ~= serial then return warn("no complete current offer") end
  local origin = offer.origin
  if not source_ok(origin) or not api.nvim_win_is_valid(origin.win)
      or api.nvim_win_get_buf(origin.win) ~= origin.buf
      or not api.nvim_buf_get_option(origin.buf, "modifiable")
      or api.nvim_buf_get_option(origin.buf, "readonly") then
    return warn("source changed; discard this preview")
  end
  -- Byte-based cursor offsets and one API edit preserve both original suffix
  -- and source indentation. Model text is never interpreted as an Ex command.
  local lines = vim.split(offer.text, "\n", { plain = true })
  local ok = pcall(api.nvim_buf_set_text, origin.buf, origin.row, origin.col,
    origin.row, origin.col, lines)
  if not ok then return warn("insertion failed") end
  discard_offer(preview)
  close_preview(offer.win)
  api.nvim_set_current_win(origin.win)
end

local function consume(state, line)
  if pending ~= state or state.id ~= serial then return end
  if state.kind ~= "status" and not source_ok(state.origin) then
    cancel("Source changed; request discarded.")
    return
  end
  if #line > 25000 then cancel("Oversized local event; no edit accepted."); return end
  local ok, event = pcall(fn.json_decode, line)
  if not ok or type(event) ~= "table" or type(event.text) ~= "string" then
    cancel("Invalid local reply; no edit accepted.")
    return
  end
  if event.event == "delta" then
    state.text = state.text .. event.text
    if #state.text > 4096 then cancel("Oversized response; no edit accepted."); return end
    -- A partial replacement would misleadingly look like a deletion of the
    -- rest of the selection. Only show its diff after a complete response.
    if not state.selection then render(state, state.text) end
  elseif event.event == "done" then
    if event.text == "" or #event.text > 4096 then
      cancel("Invalid response; no edit accepted.")
      return
    end
    if state.selection then
      local compared, patch = pcall(replacement_diff, state.selection, event.text)
      if not compared then cancel("Local diff unavailable; no edit accepted."); return end
      render(state, patch)
    else
      render(state, event.text)
    end
    if state.kind == "complete" then
      local offer = { id = state.id, origin = state.origin, win = state.win, text = event.text }
      -- Neovim >=0.10 supports nonmutating inline virtual text. Show only
      -- the first line at the captured source cursor; keep the full multiline
      -- response in the floating preview. Older versions remain preview-only.
      if fn.has("nvim-0.10") == 1 and source_ok(state.origin) then
        local first = event.text:match("^[^\n]*")
        if first and first ~= "" then
          local marked, id = pcall(api.nvim_buf_set_extmark, state.origin.buf,
            ghost_ns, state.origin.row, state.origin.col, {
              virt_text = {{first, "Comment"}}, virt_text_pos = "inline",
            })
          if marked then offer.mark = id end
        end
      end
      offers[state.preview] = offer
    end
    api.nvim_buf_set_var(state.preview, "neural_systems_ready", 1)
    pending = nil
  else
    cancel("Unknown local event; no edit accepted.")
  end
end

local function on_stdout(state, chunks)
  if pending ~= state then return end
  -- Neovim delivers arbitrary partial lines. Only complete JSON lines are
  -- parsed; cap the outstanding fragment and discard stale callbacks.
  if not chunks or #chunks == 0 then return end
  state.fragment = state.fragment .. chunks[1]
  if #state.fragment > 25000 then cancel("Oversized local event."); return end
  for i = 2, #chunks do
    if pending ~= state then return end
    consume(state, state.fragment)
    state.fragment = chunks[i]
    if #state.fragment > 25000 then cancel("Oversized local event."); return end
  end
end

local function start(kind, args)
  local port = vim.g.neural_systems_port or 8080
  if type(port) ~= "number" or port % 1 ~= 0 or port < 1 or port > 65535 then
    return warn("invalid loopback port")
  end
  local py = fn.has("win32") == 1 and fn.executable("python") == 1 and "python"
    or fn.executable("python3") == 1 and "python3"
    or fn.executable("python") == 1 and "python" or nil
  if not py then return warn("Python 3 helper is required") end
  local buf, win = api.nvim_get_current_buf(), api.nvim_get_current_win()
  local cursor = api.nvim_win_get_cursor(win)
  local origin = { buf = buf, win = win, tick = api.nvim_buf_get_changedtick(buf),
    row = cursor[1] - 1, col = cursor[2] }
  local request, selection
  if kind == "status" then
    request = { mode = "status" }
  else
    if api.nvim_buf_get_option(buf, "buftype") ~= ""
      or not api.nvim_buf_get_option(buf, "modifiable")
      or api.nvim_buf_get_option(buf, "readonly") then
      return warn("requires an editable file buffer")
    end
    local prompt
    if kind == "complete" then
      local prefix = api.nvim_buf_get_lines(buf, origin.row, origin.row + 1, false)[1]:sub(1, origin.col)
      for row = origin.row - 1, math.max(0, origin.row - 63), -1 do
        local prev = api.nvim_buf_get_lines(buf, row, row + 1, false)[1]
        if #prev + 1 + #prefix > 8192 then break end
        prefix = prev .. "\n" .. prefix
      end
      prompt = prefix
    else
      if args.bang and args.range == 0 then return warn("specify a line range for a diff preview") end
      local first = args.range > 0 and args.line1 - 1 or math.max(0, origin.row - 63)
      local last = args.range > 0 and args.line2 or origin.row + 1
      if last - first > 64 then return warn("select at most 64 lines") end
      local code = table.concat(api.nvim_buf_get_lines(buf, first, last, false), "\n")
      local instruction = instructions[kind]
      if args.bang then
        selection = { text = code, first = first + 1, last = last }
        instruction = replacement_instructions[kind]
          .. " Return only the complete replacement lines. No commentary, diff headers or Markdown fences."
      end
      prompt = instruction .. "\nQuestion: " .. args.args .. "\nCode context:\n" .. code .. "\nAnswer:\n"
    end
    if #prompt == 0 or #prompt > 8192 then return warn("empty or oversized context (maximum 8192 bytes)") end
    request = { mode = "stream", prompt = prompt }
  end

  cancel("Request superseded; no edit accepted.")
  local preview = api.nvim_create_buf(false, true)
  api.nvim_buf_set_option(preview, "bufhidden", "wipe")
  api.nvim_buf_set_option(preview, "swapfile", false)
  api.nvim_buf_set_option(preview, "modeline", false)
  local width = math.max(1, math.min(100, vim.o.columns - 4))
  local height = math.max(1, math.min(20, vim.o.lines - 4))
  local preview_win = api.nvim_open_win(preview, true, {
    relative = "editor", row = math.max(0, math.floor((vim.o.lines - height - 2) / 2)),
    col = math.max(0, math.floor((vim.o.columns - width - 2) / 2)),
    width = width, height = height, border = "single", style = "minimal",
  })
  local state = { id = serial, origin = origin, preview = preview, win = preview_win,
    kind = kind, selection = selection, text = "", fragment = "" }
  pending = state
  api.nvim_buf_set_var(preview, "neural_systems_ready", 0)
  render(state, "")
  vim.keymap.set("n", "q", function() close_preview(preview_win) end, { buffer = preview })
  if kind == "complete" then
    vim.keymap.set("n", "<CR>", accept, { buffer = preview })
  end
  state.job = fn.jobstart({ py, "-I", helper, "--port", tostring(port) }, {
    on_stdout = function(_, data)
      vim.schedule(function() on_stdout(state, data) end)
    end,
    on_exit = function()
      -- Let already-queued stdout callbacks finish before declaring failure.
      vim.defer_fn(function()
        if pending == state then cancel("Local request ended without complete response; no edit accepted.") end
      end, 50)
    end,
    on_stderr = function() end,
  })
  if state.job <= 0 then cancel("Unable to start local helper."); return end
  local ok = pcall(fn.chansend, state.job, fn.json_encode(request))
  pcall(fn.chanclose, state.job, "stdin")
  if not ok then cancel("Unable to send local request."); return end
  vim.defer_fn(function()
    if pending == state then cancel("Local request timed out; no edit accepted.") end
  end, 18000)
end

function M.setup(root)
  helper = root .. "/../vim/client.py"
  for kind, _ in pairs(instructions) do
    local action = kind
    api.nvim_create_user_command("NS" .. kind:sub(1,1):upper() .. kind:sub(2),
      function(args) start(action, args) end,
      { nargs = "*", range = true, bang = replacement_instructions[action] ~= nil })
  end
  api.nvim_create_user_command("NSComplete", function(args) start("complete", args) end, {})
  api.nvim_create_user_command("NSStatus", function(args) start("status", args) end, {})
  api.nvim_create_user_command("NSAccept", accept, {})
  api.nvim_create_user_command("NSCancel", function() cancel("Request cancelled; no edit accepted.") end, {})
  local group = api.nvim_create_augroup("NeuralSystemsNativeLocal", { clear = true })
  api.nvim_create_autocmd({ "TextChanged", "TextChangedI" }, { group = group, callback = function(event)
    if pending and pending.origin.buf == event.buf and not source_ok(pending.origin) then
      cancel("Source changed; request discarded.")
    end
    for preview, offer in pairs(offers) do
      if offer.origin.buf == event.buf and not source_ok(offer.origin) then discard_offer(preview) end
    end
  end })
  api.nvim_create_autocmd("BufWipeout", { group = group, callback = function(event)
    discard_offer(event.buf)
    for preview, offer in pairs(offers) do
      if offer.origin.buf == event.buf then discard_offer(preview) end
    end
    if pending and (pending.preview == event.buf or pending.origin.buf == event.buf) then cancel() end
  end })
end

return M
