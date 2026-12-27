# Neural Systems editor integration for Vim

A repo-local Vimscript plugin for the existing `nsr serve` HTTP interface. It installs nothing automatically. Needs a Vim/Neovim build with JSON and Python 3.8+ on PATH. Start your own trusted local server with the server-enabled `nsr serve <model> --host 127.0.0.1 --port 8080`. Verify that no other process is listening on that port. The default client remains unauthenticated; S2 adds an explicit opt-in bearer credential for a trusted local daemon.

From the project directory, enable the plugin in this session with `:source integrations/vim/plugin/neural_systems.vim`. On Windows use forward slashes for this editor command. Optionally set `let g:neural_systems_port = 8081` for another **local** port.

### Optional local authentication (S2)

When the trusted daemon requires a bearer key, explicitly set the environment variable
`NS_EDITOR_API_KEY` in the editor process (or in the environment from which it is launched)
to the same credential configured for that daemon. The helper validates 1–4096 visible
ASCII characters before connecting and sends one `Authorization` bearer header for both
completion modes and the health query. An unset `NS_EDITOR_API_KEY` omits the header; a
present but malformed value is rejected. `NS_API_KEY` is intentionally **not** inherited as
an editor authorization credential. Neither value should be put in prompts, command-line
arguments, source files, or logs.

This opt-in is for the currently configured numeric loopback port only. Ensure that
`127.0.0.1` at that port is your trusted Neural Systems instance before enabling the key;
the helper does not identify or authenticate the process listening on the port. It
does not follow redirects, discover proxies, or support remote endpoints. Unset the
editor key before changing to another untrusted port. Loopback HTTP is not TLS.

## Phase V.2 asynchronous commands

Vim with `+job +channel +timers` supports these explicit commands through the shared local daemon:

- `:NSAsk question`, `:NSChat question`, `:NSExplain`, `:NSReview`, `:NSDocument`.
- `:NSFix`, `:NSOptimize`, `:NSRefactor`, `:NSTest`, `:NSDebug` produce **text preview only**. They never run tools, compile, test or apply a patch automatically.
- `:NSComplete`: streaming preview of completion before the current cursor. Press Enter or `:NeuralSystemsAccept` **after the full response arrives** to insert exactly its text. Press q to discard.
- `:NSStatus`: query the same daemon's `/health`.
- `:NSCancel`: stop the client's owned helper and invalidate any outstanding offer.

For code explanations and other actions, select full lines in Visual mode (or specify an Ex line range, e.g. `:5,12NSExplain`); the request contains only those lines or at most the preceding 64 lines ending at the cursor. Completion sends the original line prefix and up to 63 earlier lines, preserving existing indentation/suffix instead of rewriting surrounding text. Limit is 8192 UTF-8 bytes including action instructions; oversize input is rejected. Requests are async, SSE frames arrive incrementally, capped at 64 model tokens, 256 KiB event wire data, 4 KiB generated UTF-8 bytes before newline normalization and a 15-second helper deadline (18-second editor watchdog). Streaming CRLF and standalone CR normalize to LF even when CR/LF are split across separate SSE events; the accepted text matches the corresponding synchronous reply. Closing the preview, modifying the source while requesting, or issuing another request invalidates stale offers. Cancellation closes the HTTP client; server cooperative handling on SSE disconnect is possible, but remote execution termination is not confirmed by the editor.

This integration remains optional and does not install a daemon, authenticate to remote APIs, read other buffers or execute generated code. It uses the numeric loopback address, no redirects/proxies, one local helper per request and no additional model loading. Even locally, use a trusted daemon; its own logging/permissions are separate. See [native Neovim Lua integration](../neovim/README.md) for floating and inline previews.

## Synchronous compatibility / command-line fallback

Put the cursor where text should be inserted (immediately before the current character) and run `:NeuralSystemsComplete`. Review the scratch preview, then press Enter or run `:NeuralSystemsAccept` to insert it. Press q to discard. Editing the original buffer invalidates the preview. Normal undo reverts the entire insertion.

The legacy `:NeuralSystemsComplete` remains synchronous. When Vim has jobs and channels, it waits on the helper's direct argv/stdio pipe without invoking a shell or creating shell-redirection temporary files. This avoids Git/MSYS Vim's POSIX temporary-path conflict with native Windows PowerShell/Python. Neovim uses argv-based `system()`; older Vim without channels retains a shell-quoted fallback (or use the CLI below). Only the current line prefix plus up to 63 full preceding lines (8 KiB total) are sent. The POST goes directly to `127.0.0.1:<port>/v1/completions` with a 64-token output budget; nonstreaming replies are capped at 64 KiB, generated text at 4 KiB. Allow up to 15 seconds for the local server (18-second pipe watchdog). Output is treated as text, never an editor command.

The same bounded CLI adapter can be run manually, even without an editor or GUI:

```powershell
ConvertTo-Json -Compress -InputObject 'fn main() {' | python -I integrations/vim/client.py --port 8080
```

It calls the resident daemon, not a second model process. Python is only an optional editor transport helper; Neural Systems training and inference remain Rust-native.

## Independent smoke tests

From the repository root, run:

```powershell
# Optional explicit paths. Omit a variable if the corresponding editor is on PATH.
$env:NS_TEST_VIM = 'C:/Program Files/Git/usr/bin/vim.exe'
$env:NS_TEST_NVIM = 'C:/Program Files/Neovim/bin/nvim.exe' # only if installed here
# Optional Git/MSYS binary lookup; modern job/channel calls don't use the configured shell:
$env:PATH = 'C:/Program Files/Git/usr/bin;' + $env:PATH
python -B -m unittest discover -s integrations/vim/tests -p "test_*.py" -v
```

For native Windows Vim/Neovim, keep the editor's normal shell configuration instead of applying the Git/MSYS shell example. On Linux/macOS, simply use `NS_TEST_VIM` / `NS_TEST_NVIM` if the editors are not already on PATH. The mock server suite exercises each editor separately and skips unavailable binaries; a skipped test is not a verified editor. The S2 test file `test_s2_editor_transport.py` also invokes the actual Python adapter against loopback fixtures, checking CR/LF split parity, streaming completeness, text bounds, explicit editor authorization, unset/wrong/malformed keys, and no redirect following. Only synthetic keys are used. If Vim is available, this suite also checks the actual headless editor's authenticated synchronous preview, asynchronous insertion, and health query against the protected fixture. These tests do not attest a live-model endpoint or native Neovim UI.

For a separate **opt-in** real model integration test, additionally set these variables to an existing server-enabled Phase V binary and local model. Run this only when no other training, compilation or benchmark task is using the host's available resources.

```powershell
$env:NS_LIVE_NSR = (Resolve-Path target/debug/nsr.exe).Path
$env:NS_LIVE_MODEL = (Resolve-Path models_cache/gguf/qwen2.5-0.5b-instruct-q4_k_m.gguf).Path
python -B -m unittest discover -s integrations/vim/tests -p "test_live_model.py" -v
```

This suite launches an owned CPU-only one-thread server on `127.0.0.1` with an ephemeral port, verifies `/health`, requests completion for a synthetic snippet, and terminates the child server on exit. By default, live-model tests are skipped unless `NS_LIVE_NSR` and `NS_LIVE_MODEL` are set.
