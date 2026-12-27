" Manual, loopback-only completion. No automatic requests, mappings or startup I/O.
if exists('g:loaded_neural_systems_local') | finish | endif
let g:loaded_neural_systems_local = 1
let s:helper = expand('<sfile>:p:h:h') . '/client.py'

function! s:Warn(msg) abort
  echohl WarningMsg | echo 'Neural Systems: ' . a:msg | echohl None
endfunction

" Retain synchronous legacy behavior without Vim's shell redirection tempfiles
" whenever native channels exist. In Git/MSYS Vim a native Windows shell or
" Python process can disagree with the POSIX /tmp path used by system().
function! s:CompletePipe(py, port, input) abort
  let job = job_start([a:py, '-I', s:helper, '--port', string(a:port)],
        \ {'in_io':'pipe', 'out_io':'pipe', 'out_mode':'raw', 'err_io':'null'})
  try
    if job_status(job) ==# 'fail' | throw 'helper unavailable' | endif
    let ch = job_getchannel(job)
    call ch_sendraw(ch, a:input)
    call ch_close_in(ch)
    let response = ''
    let start = reltime()
    while 1
      let out_state = ch_status(ch, {'part':'out'})
      if out_state ==# 'closed' && job_status(job) !=# 'run' | break | endif
      if out_state ==# 'open' || out_state ==# 'buffered'
        let response .= ch_readraw(ch, {'part':'out','timeout':100})
      else
        sleep 10m
      endif
      if strlen(response) > 25000 || reltimefloat(reltime(start)) > 18.0
        throw 'helper response limit or timeout'
      endif
    endwhile
    if job_status(job) !=# 'dead' || get(job_info(job), 'exitval', -1) != 0
      throw 'helper request failed'
    endif
    return response
  finally
    if job_status(job) ==# 'run' | call job_stop(job) | endif
  endtry
endfunction

function! s:Complete() abort
  if &buftype !=# '' || !&modifiable || &readonly
    return s:Warn('requires an editable file buffer')
  endif
  let port = get(g:, 'neural_systems_port', 8080)
  if type(port) != type(0) || port < 1 || port > 65535
    return s:Warn('invalid loopback port')
  endif
  let py = (has('win32') || has('win32unix')) && executable('python') ? 'python' : (executable('python3') ? 'python3' : (executable('python') ? 'python' : ''))
  if empty(py) | return s:Warn('Python 3 is required') | endif
  let row = line('.')
  let off = col('.') - 1
  let prefix = strpart(getline(row), 0, off)
  if strlen(prefix) > 8192 | return s:Warn('current line prefix exceeds 8192 bytes') | endif
  let n = row - 1
  while n > 0 && n >= row - 63
    let prev = getline(n)
    if strlen(prev) + 1 + strlen(prefix) > 8192 | break | endif
    let prefix = prev . "\n" . prefix
    let n -= 1
  endwhile
  if empty(prefix) | return s:Warn('no text before cursor') | endif
  let origin = {'win':win_getid(), 'buf':bufnr('%'), 'tick':b:changedtick, 'row':row, 'off':off}
  " Only fixed executable, trusted plugin path and validated integer are command arguments.
  try
    if has('nvim')
      " Neovim supports argv lists and avoids quoting via the configured shell.
      let response = system([py, '-I', s:helper, '--port', string(port)], json_encode(prefix))
      if v:shell_error | throw 'request failed' | endif
    elseif has('job') && has('channel') && exists('*reltimefloat')
      let response = s:CompletePipe(py, port, json_encode(prefix))
    else
      " Older Vim without native channels: preserve the manual CLI fallback.
      let response = system(py . ' -I ' . shellescape(s:helper) . ' --port ' . port, json_encode(prefix))
      if v:shell_error | throw 'request failed' | endif
    endif
  catch
    return s:Warn('request failed; check the local server and helper')
  endtry
  try
    let data = json_decode(response)
    if type(data) != type({}) || type(get(data,'text',0)) != type('') || empty(data.text)
      return s:Warn('invalid or empty response')
    endif
  catch
    return s:Warn('invalid JSON response')
  endtry
  let origin.text = data.text
  botright new
  setlocal buftype=nofile bufhidden=wipe noswapfile nobuflisted
  let b:neural_systems_offer = origin
  call setline(1, split(data.text, "\n", 1))
  setlocal nomodified nomodifiable
  nnoremap <silent><buffer> q :close<CR>
  nnoremap <silent><buffer> <CR> :NeuralSystemsAccept<CR>
  echo 'Neural Systems preview: Enter accepts, q discards'
endfunction

function! s:Accept() abort
  if !exists('b:neural_systems_offer') | return s:Warn('open the completion preview first') | endif
  let p = b:neural_systems_offer
  if has_key(p, 'serial') && p.serial != s:serial
    return s:Warn('request was superseded or cancelled; discard this preview')
  endif
  let preview = win_getid()
  if !win_gotoid(p.win) | return s:Warn('source window no longer exists') | endif
  if bufnr('%') != p.buf || b:changedtick != p.tick || !&modifiable || &readonly
    call win_gotoid(preview)
    return s:Warn('source changed; discard this preview')
  endif
  let old = getline(p.row)
  let parts = split(p.text, "\n", 1)
  let parts[0] = strpart(old, 0, p.off) . parts[0]
  let parts[-1] .= strpart(old, p.off)
  call setline(p.row, parts[0])
  if len(parts) > 1
    undojoin
    call append(p.row, parts[1:])
  endif
  if win_gotoid(preview) | close | endif
  call win_gotoid(p.win)
endfunction

command! NeuralSystemsComplete call <SID>Complete()
command! NeuralSystemsAccept call <SID>Accept()

" Additive asynchronous commands for Vim builds with +job/+channel/+timers.
" Neovim users should source integrations/neovim/plugin/neural_systems.lua instead.
let s:serial = 0
let s:pending = {}
let s:job = v:null
let s:timer = -1

function! s:Cancel() abort
  let s:serial += 1
  let s:pending = {}
  if s:timer != -1
    call timer_stop(s:timer)
    let s:timer = -1
  endif
  if has('job') && type(s:job) == v:t_job && job_status(s:job) ==# 'run'
    call job_stop(s:job)
  endif
  let s:job = v:null
endfunction

function! s:Current(id) abort
  return a:id == s:serial && !empty(s:pending) && bufexists(s:pending.preview)
endfunction

function! s:SourceOK() abort
  return s:pending.kind ==# 'status'
        \ || (bufexists(s:pending.origin.buf)
        \ && getbufvar(s:pending.origin.buf, 'changedtick') == s:pending.origin.tick)
endfunction

function! s:Render(id, text) abort
  if !s:Current(a:id) | return | endif
  let buf = s:pending.preview
  call setbufvar(buf, '&modifiable', 1)
  call deletebufline(buf, 1, '$')
  call setbufline(buf, 1, empty(a:text) ? ['Waiting for local Neural Systems...'] : split(a:text, "\n", 1))
  call setbufvar(buf, '&modified', 0)
  call setbufvar(buf, '&modifiable', 0)
endfunction

function! s:Timeout(id, timer) abort
  if s:Current(a:id)
    call s:Render(a:id, 'Neural Systems request timed out; no edit accepted.')
    call s:Cancel()
  endif
endfunction

function! s:Output(id, channel, msg) abort
  if !s:Current(a:id) | return | endif
  if !s:SourceOK()
    call s:Render(a:id, 'Source changed; request discarded.')
    call s:Cancel()
    return
  endif
  try
    if strlen(a:msg) > 25000 | throw 'oversized event' | endif
    let event = json_decode(a:msg)
    if type(event) != v:t_dict || type(get(event, 'text', 0)) != v:t_string
      throw 'invalid event'
    endif
    if get(event, 'event', '') ==# 'delta'
      let s:pending.text .= event.text
      if strlen(s:pending.text) > 4096 | throw 'oversized output' | endif
      call s:Render(a:id, s:pending.text)
    elseif get(event, 'event', '') ==# 'done'
      if empty(event.text) || strlen(event.text) > 4096 | throw 'invalid output' | endif
      call s:Render(a:id, event.text)
      if s:pending.kind ==# 'complete'
        let offer = extend(copy(s:pending.origin), {'text': event.text, 'serial': a:id})
        call setbufvar(s:pending.preview, 'neural_systems_offer', offer)
      endif
      call setbufvar(s:pending.preview, 'neural_systems_ready', 1)
      " The helper has read the complete stream. Pending callbacks can no
      " longer mutate this preview; stop only our own deadline timer.
      if s:timer != -1 | call timer_stop(s:timer) | let s:timer = -1 | endif
      let s:pending = {}
      let s:job = v:null
    else
      throw 'unknown event'
    endif
  catch
    call s:Render(a:id, 'Invalid local reply; no edit accepted.')
    call s:Cancel()
  endtry
endfunction

function! s:Closed(id, channel) abort
  if s:Current(a:id)
    call s:Render(a:id, 'Local request ended without a complete response; no edit accepted.')
    call s:Cancel()
  endif
endfunction

function! s:CheckStale(buf) abort
  if !empty(s:pending)
    if s:pending.preview == a:buf && !bufexists(a:buf)
      call s:Cancel()
    elseif s:pending.origin.buf == a:buf && !s:SourceOK()
      call s:Render(s:serial, 'Source changed; request discarded.')
      call s:Cancel()
    endif
  endif
endfunction

function! s:Wipe(buf) abort
  if !empty(s:pending) && (s:pending.preview == a:buf || s:pending.origin.buf == a:buf)
    call s:Cancel()
  endif
endfunction

augroup NeuralSystemsLocalAsync
  autocmd!
  autocmd TextChanged,TextChangedI * call <SID>CheckStale(str2nr(expand('<abuf>')))
  autocmd BufWipeout * call <SID>Wipe(str2nr(expand('<abuf>')))
augroup END

let s:instructions = {
      \ 'ask': 'Answer the question concisely.',
      \ 'chat': 'Respond to the user in a concise engineering conversation.',
      \ 'explain': 'Explain the selected code.',
      \ 'fix': 'Suggest a patch as text only. Do not execute anything.',
      \ 'optimize': 'Suggest measured, correctness-preserving optimizations as text.',
      \ 'refactor': 'Suggest a behavior-preserving refactoring as a textual patch.',
      \ 'test': 'Suggest tests as text only; do not run them.',
      \ 'debug': 'Explain the probable diagnostic cause and a possible textual patch.',
      \ 'review': 'Review the supplied code or diff and identify concrete issues.',
      \ 'document': 'Suggest documentation for the code as text only.'}

function! s:Async(kind, first, last, ranged, question) abort
  if has('nvim') || !has('job') || !has('channel') || !has('timers')
    return s:Warn('requires Vim +job/+channel/+timers; use the native Neovim plugin or legacy completion')
  endif
  let port = get(g:, 'neural_systems_port', 8080)
  if type(port) != v:t_number || port < 1 || port > 65535
    return s:Warn('invalid loopback port')
  endif
  let py = (has('win32') || has('win32unix')) && executable('python') ? 'python' : (executable('python3') ? 'python3' : (executable('python') ? 'python' : ''))
  if empty(py) | return s:Warn('Python 3 helper is required') | endif
  let row = line('.')
  let off = col('.') - 1
  let origin = {'win':win_getid(), 'buf':bufnr('%'), 'tick':b:changedtick, 'row':row, 'off':off}
  if a:kind ==# 'status'
    let request = {'mode':'status'}
  else
    if &buftype !=# '' || !&modifiable || &readonly
      return s:Warn('requires an editable file buffer')
    endif
    if a:kind ==# 'complete'
      let prefix = strpart(getline(row), 0, off)
      let n = row - 1
      while n > 0 && n >= row - 63
        let prev = getline(n)
        if strlen(prev) + 1 + strlen(prefix) > 8192 | break | endif
        let prefix = prev . "\n" . prefix
        let n -= 1
      endwhile
      let prompt = prefix
    else
      " A visual/range command sends exactly the selected full lines.
      " Otherwise send at most the last 64 lines ending at the cursor row.
      let first = a:ranged ? a:first : max([1,row-63])
      let last = a:ranged ? a:last : row
      if last - first >= 64 | return s:Warn('select at most 64 lines') | endif
      let prompt = s:instructions[a:kind] . "\nQuestion: " . a:question
            \ . "\nCode context:\n" . join(getline(first,last),"\n") . "\nAnswer:\n"
    endif
    if empty(prompt) || strlen(prompt) > 8192
      return s:Warn('empty or oversized context (maximum 8192 bytes)')
    endif
    let request = {'mode':'stream','prompt':prompt}
  endif
  call s:Cancel()
  let id = s:serial
  botright new
  setlocal buftype=nofile bufhidden=wipe noswapfile nobuflisted
  let s:pending = {'origin':origin,'preview':bufnr('%'),'kind':a:kind,'text':''}
  let b:neural_systems_ready = 0
  call s:Render(id, '')
  nnoremap <silent><buffer> q :close<CR>
  if a:kind ==# 'complete'
    nnoremap <silent><buffer> <CR> :NeuralSystemsAccept<CR>
  endif
  let s:job = job_start([py, '-I', s:helper, '--port', string(port)], {
        \ 'out_mode':'nl', 'out_cb':function('s:Output',[id]),
        \ 'err_io':'null', 'close_cb':function('s:Closed',[id])})
  if job_status(s:job) !=# 'run'
    call s:Render(id, 'Unable to start local helper.')
    call s:Cancel()
    return
  endif
  call ch_sendraw(job_getchannel(s:job), json_encode(request))
  call ch_close_in(job_getchannel(s:job))
  let s:timer = timer_start(18000, function('s:Timeout',[id]))
endfunction

function! s:UserCancel() abort
  if !empty(s:pending)
    call s:Render(s:serial, 'Request cancelled; no edit accepted.')
  endif
  if exists('b:neural_systems_offer') | unlet b:neural_systems_offer | endif
  call s:Cancel()
endfunction

command! -nargs=* -range NSAsk call <SID>Async('ask', <line1>, <line2>, <range>, <q-args>)
command! -nargs=* -range NSChat call <SID>Async('chat', <line1>, <line2>, <range>, <q-args>)
command! -nargs=* -range NSExplain call <SID>Async('explain', <line1>, <line2>, <range>, <q-args>)
command! -nargs=* -range NSFix call <SID>Async('fix', <line1>, <line2>, <range>, <q-args>)
command! -nargs=* -range NSOptimize call <SID>Async('optimize', <line1>, <line2>, <range>, <q-args>)
command! -nargs=* -range NSRefactor call <SID>Async('refactor', <line1>, <line2>, <range>, <q-args>)
command! -nargs=* -range NSTest call <SID>Async('test', <line1>, <line2>, <range>, <q-args>)
command! -nargs=* -range NSDebug call <SID>Async('debug', <line1>, <line2>, <range>, <q-args>)
command! -nargs=* -range NSReview call <SID>Async('review', <line1>, <line2>, <range>, <q-args>)
command! -nargs=* -range NSDocument call <SID>Async('document', <line1>, <line2>, <range>, <q-args>)
command! NSComplete call <SID>Async('complete', 0, 0, 0, '')
command! NSStatus call <SID>Async('status', 0, 0, 0, '')
command! NSCancel call <SID>UserCancel()
