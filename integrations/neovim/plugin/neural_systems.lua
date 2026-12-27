-- Opt-in native Lua entry point. No startup request or automatic source edits.
if vim.g.loaded_neural_systems_native_lua then
  return
end
local file = debug.getinfo(1, "S").source:sub(2)
local root = vim.fn.fnamemodify(file, ":p:h:h")
dofile(root .. "/lua/neural_systems/init.lua").setup(root)
vim.g.loaded_neural_systems_native_lua = true
