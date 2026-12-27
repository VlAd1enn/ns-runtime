"""Lightweight loopback SSE/health and real headless editor tests; no model."""
import contextlib
import http.server
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT))
import client


@contextlib.contextmanager
def mock_server(finish=True, slow=False):
    seen = []
    first_event = threading.Event()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append((self.path, None))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"runtime":"neural_systems","model":"fixture","ready":true}')

        def do_POST(self):
            seen.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            try:
                for part in ('X', '\nY'):
                    self.wfile.write(('data: ' + json.dumps(
                        {'choices': [{'text': part, 'finish_reason': None}]}) + '\n\n').encode())
                    self.wfile.flush()
                    first_event.set()
                    if slow:
                        time.sleep(.5)
                if finish:
                    self.wfile.write(b'data: {"choices":[{"text":"","finish_reason":"stop"}]}\n\ndata: [DONE]\n\n')
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def log_message(self, *_):
            pass

    with http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
        thread.start()
        try:
            yield server.server_port, seen, first_event
        finally:
            server.shutdown()
            thread.join()


def editor_binary(native):
    if native:
        return os.environ.get('NS_TEST_NVIM') or shutil.which('nvim')
    return os.environ.get('NS_TEST_VIM') or shutil.which('vim')


class AsyncTests(unittest.TestCase):
    def test_sse_wire_and_only_complete_acceptance_marker(self):
        for finish in (True, False):
            with mock_server(finish=finish) as (port, seen, _):
                events = []
                if finish:
                    client.request_stream("alpha", port, events.append)
                    self.assertEqual(events[-1], {"event": "done", "text": "X\nY"})
                else:
                    with self.assertRaises(ValueError):
                        client.request_stream("alpha", port, events.append)
                    self.assertFalse(any(e["event"] == "done" for e in events))
                self.assertEqual(seen, [('/v1/completions',
                    {"prompt": "alpha", "stream": True, "temperature": 0.0, "max_tokens": 64})])

    def test_status(self):
        with mock_server() as (port, seen, _):
            self.assertIn("model: fixture", client.status(port))
            self.assertEqual(seen, [('/health', None)])

    def test_vim_async_commands_and_preview(self):
        self.editor_smoke(False)

    def test_neovim_native_lua_commands_and_preview(self):
        self.editor_smoke(True)

    def test_neovim_selected_replacement_diff_never_applies(self):
        editor = editor_binary(True)
        if not editor:
            self.skipTest("requested editor not installed")
        with mock_server() as (port, seen, _), tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / 'diff.vim'
            script.write_text(
                'set encoding=utf-8\nset nomore\nluafile integrations/neovim/plugin/neural_systems.lua\n'
                f'let g:neural_systems_port = {port}\n'
                'function! WaitForDiff() abort\n'
                '  for i in range(250)\n'
                '    if get(b:,"neural_systems_ready",0) | return 1 | endif\n'
                '    sleep 20m\n'
                '  endfor\n'
                '  return 0\n'
                'endfunction\n'
                'let source = ["outside-left", "old α", "old β", "X", "Y", "outside-right"]\n'
                'call setline(1, source)\nlet sourcewin=win_getid()\nlet tick=b:changedtick\n'
                'NSFix!\ncall assert_equal(sourcewin, win_getid())\n'
                '2,3NSFix! check this\ncall assert_true(WaitForDiff())\n'
                'call assert_match("^--- a/selection.*source lines 2-3", getline(1))\n'
                'call assert_match("^+++ b/selection", getline(2))\n'
                'call assert_match("^@@ -1,2 +1,2 @@", getline(3))\n'
                'call assert_equal(["-old α", "-old β", "+X", "+Y"], getline(4,"$"))\n'
                'call assert_false(&l:modifiable)\ncall assert_false(&l:modeline)\n'
                'NSAccept\ncall assert_notequal(sourcewin, win_getid())\nclose\n'
                '4,5NSRefactor!\ncall assert_true(WaitForDiff())\n'
                'call assert_equal(["No line changes in the selected range."], getline(1,"$"))\n'
                'close\ncall assert_equal(tick,b:changedtick)\ncall assert_equal(source,getline(1,"$"))\n'
                'if !empty(v:errors) | for err in v:errors | echom err | endfor | cquit 1 | endif\nqa!\n',
                encoding='utf-8')
            result = subprocess.run(
                [editor, '--headless', '-u', 'NONE', '-i', 'NONE', '-n', '-V1', '-S', script.as_posix()],
                cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout.decode('utf-8', 'replace'))
            self.assertEqual([path for path, _ in seen], ['/v1/completions'] * 2)
            for (_, body), selection in zip(seen, ['old α\nold β', 'X\nY']):
                self.assertTrue(body['stream'])
                self.assertIn('Return only the complete replacement lines', body['prompt'])
                self.assertIn('Code context:\n' + selection + '\nAnswer:', body['prompt'])
                self.assertNotIn('outside-', body['prompt'])

    def editor_smoke(self, native):
        editor = editor_binary(native)
        if not editor:
            self.skipTest("requested editor not installed")
        with mock_server(slow=True) as (port, seen, _), tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / 'async.vim'
            plugin = 'luafile integrations/neovim/plugin/neural_systems.lua' if native else 'source integrations/vim/plugin/neural_systems.vim'
            accept = 'NSAccept' if native else 'NeuralSystemsAccept'
            script.write_text(
                'set encoding=utf-8\nset nomore\n' + plugin + '\n'
                f'let g:neural_systems_port = {port}\n'
                'function! WaitFor(pattern) abort\n'
                '  for i in range(250)\n'
                '    if join(getline(1,"$"),"\\n") =~# a:pattern | return 1 | endif\n'
                '    sleep 20m\n'
                '  endfor\n'
                '  return 0\n'
                'endfunction\n'
                'function! WaitReady() abort\n'
                '  for i in range(250)\n'
                '    if get(b:,"neural_systems_ready",0) | return 1 | endif\n'
                '    sleep 20m\n'
                '  endfor\n'
                '  return 0\n'
                'endfunction\n'
                'call setline(1, ["alpha","beforeAFTER"])\n'
                'call cursor(2,7)\nlet sourcewin=win_getid()\n'
                'NSComplete\n'
                'call assert_notequal(sourcewin, win_getid())\n'
                'call assert_true(WaitFor("^X$"))\n'  # partial delta before final
                f'{accept}\n'
                'call assert_notequal(sourcewin, win_getid())\n'
                'call assert_true(WaitFor("X\\nY"))\n'
                'call assert_true(WaitReady())\n'
                f'{accept}\n'
                'call assert_equal(sourcewin,win_getid())\n'
                'call assert_equal(["alpha","beforeX","YAFTER"],getline(1,"$"))\n'
                '1,1NSExplain\n'
                'call assert_true(WaitFor("X\\nY"))\ncall assert_true(WaitReady())\n'
                f'{accept}\n'
                'call assert_notequal(sourcewin,win_getid())\nclose\n'
                'call assert_equal(["alpha","beforeX","YAFTER"],getline(1,"$"))\n'
                'NSComplete\ncall assert_true(WaitFor("^X$"))\nNSCancel\n'
                f'{accept}\n'
                'call assert_notequal(sourcewin,win_getid())\nclose\n'
                'call assert_equal(["alpha","beforeX","YAFTER"],getline(1,"$"))\n'
                'NSComplete\nlet previewwin=win_getid()\ncall assert_true(WaitFor("^X$"))\n'
                'call win_gotoid(sourcewin)\ncall setline(1,"changed")\n'
                'doautocmd TextChanged\ncall win_gotoid(previewwin)\n'
                'call assert_true(WaitFor("Source changed"))\n'
                f'{accept}\n'
                'call assert_notequal(sourcewin,win_getid())\nclose\n'
                'call assert_equal(["changed","beforeX","YAFTER"],getline(1,"$"))\n'
                'NSStatus\ncall assert_true(WaitFor("model: fixture"))\nclose\n'
                'if !empty(v:errors) | for err in v:errors | echom err | endfor | cquit 1 | endif\nqa!\n',
                encoding='utf-8')
            mode = ['--headless', '-u', 'NONE'] if native else ['-es', '-Nu', 'NONE']
            result = subprocess.run([editor, *mode, '-i', 'NONE', '-n', '-V1', '-S', script.as_posix()],
                cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout.decode('utf-8', 'replace'))
            self.assertEqual(seen[0], ('/v1/completions',
                {"prompt":"alpha\nbefore","stream":True,"temperature":0.0,"max_tokens":64}))
            self.assertIn('Code context:\nalpha\nAnswer:', seen[1][1]['prompt'])
            self.assertNotIn('beforeX', seen[1][1]['prompt'])
            self.assertIn(('/health', None), seen)


if __name__ == '__main__':
    unittest.main()
