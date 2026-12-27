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
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import client


@contextlib.contextmanager
def local_response(status=200, raw=None):
    seen = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length'])))))
            self.send_response(status)
            self.send_header('Location', 'http://example.invalid/never-follow')
            self.end_headers()
            self.wfile.write(raw if raw is not None else json.dumps(
                {'choices': [{'text': 'X\nY'}]}).encode())

        def log_message(self, *args):
            pass

    with http.server.HTTPServer(('127.0.0.1', 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01})
        worker.start()
        try:
            yield server.server_port, seen
        finally:
            server.shutdown()
            worker.join()


class CompletionTests(unittest.TestCase):
    def test_wire_shape(self):
        with local_response() as (port, seen):
            self.assertEqual('X\nY', client.complete('alpha β', port))
            self.assertEqual([('/v1/completions', {'prompt': 'alpha β', 'stream': False,
                              'temperature': 0.0, 'max_tokens': 64})], seen)

    def test_limits_and_redirect(self):
        for prompt in ('', 'β' * 4097):
            with self.assertRaises(ValueError):
                client.complete(prompt, 1)
        for status, raw in [(307, b''), (200, b'not JSON'), (200, b'x' * 65537),
                            (200, b'{"choices":[{"text":"\\u0000"}]}')]:
            with local_response(status, raw) as (port, seen):
                with self.assertRaises(ValueError):
                    client.complete('a', port)
                self.assertEqual(len(seen), 1)

    def test_vim_preview_accept_and_staleness(self):
        vim = os.environ.get('NS_TEST_VIM') or shutil.which('vim')
        if not vim:
            self.skipTest('set NS_TEST_VIM to the Vim binary')
        self.check_editor(vim, False)

    def test_neovim_preview_accept_and_staleness(self):
        nvim = os.environ.get('NS_TEST_NVIM') or shutil.which('nvim')
        if not nvim:
            self.skipTest('set NS_TEST_NVIM to the Neovim binary')
        self.check_editor(nvim, True)

    def check_editor(self, vim, neovim):
        with local_response() as (port, seen), tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / 'smoke.vim'
            script.write_text(
                'set encoding=utf-8\nset nomore\n'
                'execute "source " . fnameescape("integrations/vim/plugin/neural_systems.vim")\n'
                'if !has("nvim") && has("job") && has("channel") && exists("*reltimefloat")\n'
                '  let &shell = "/nonexistent/neural-systems-test-shell"\n'
                'endif\n'
                f'let g:neural_systems_port = {port}\n'
                'call setline(1, ["alpha", "beforeAFTER"])\n'
                'call cursor(2, 7)\nlet sourcewin = win_getid()\n'
                'NeuralSystemsComplete\ncall assert_notequal(sourcewin, win_getid())\n'
                'call assert_equal(["X","Y"],getline(1,"$"))\n'
                'NeuralSystemsAccept\ncall assert_equal(sourcewin, win_getid())\n'
                'call assert_equal(["alpha","beforeX","YAFTER"],getline(1,"$"))\n'
                'call cursor(2, 5)\nNeuralSystemsComplete\nlet prevwin=win_getid()\n'
                'call win_gotoid(sourcewin)\ncall setline(1,"changed")\n'
                'call win_gotoid(prevwin)\nNeuralSystemsAccept\n'
                'call assert_equal(prevwin,win_getid())\nclose\n'
                'call assert_equal(["changed","beforeX","YAFTER"],getline(1,"$"))\n'
                'if !empty(v:errors) | cquit 1 | endif\nqa!\n', encoding='utf-8')
            mode = ['--headless', '-u', 'NONE'] if neovim else ['-es', '-Nu', 'NONE']
            result = subprocess.run([vim, *mode, '-i', 'NONE', '-n', '-V1',
                                     '-S', script.as_posix()], cwd=ROOT.parents[1],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=40)
            self.assertEqual(result.returncode, 0, result.stdout.decode('utf-8','replace'))
            self.assertEqual(seen[0][1]['prompt'], 'alpha\nbefore')
            self.assertEqual(len(seen), 2)
