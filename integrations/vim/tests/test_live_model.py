"""Opt-in editor smoke against an owned, real Neural Systems loopback CPU server."""
import collections
import contextlib
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import unittest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parents[1]
ALIAS = "ns-editor-smoke"


@contextlib.contextmanager
def local_model_server(executable, model):
    # The OS chooses a free loopback port. No pre-existing server/user buffer is used.
    args = [str(executable), "serve", str(model), "--backend", "cpu", "--threads", "1",
            "--max-ctx", "128", "--host", "127.0.0.1", "--port", "0", "--alias", ALIAS]
    process = subprocess.Popen(
        args, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    ready = threading.Event()
    lines = collections.deque(maxlen=12)
    assigned_port = []

    def drain():
        for line in process.stdout:
            lines.append(line[:200].strip())
            match = re.match(r"Neural Systems HTTP Server .* listening on http://127\.0\.0\.1:(\d+) \|", line)
            if match and not assigned_port:
                assigned_port.append(int(match.group(1)))
                ready.set()
        ready.set()

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        if not ready.wait(30) or not assigned_port or process.poll() is not None:
            raise RuntimeError("local model server did not start: " + "\n".join(lines))
        port = assigned_port[0]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/health")
            response = conn.getresponse()
            health = json.loads(response.read(65536))
            if not (response.status == 200 and health.get("runtime") == "neural_systems"
                    and health.get("model_loaded") is True and health.get("model") == ALIAS):
                raise RuntimeError("unexpected local server health response")
        finally:
            conn.close()
        yield port
    finally:
        # Never stop any other nsr instance. Only this owned child is terminated.
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        reader.join(timeout=5)
        process.stdout.close()


class LiveModelTests(unittest.TestCase):
    def smoke(self, editor, neovim):
        nsr = os.environ.get("NS_LIVE_NSR")
        model = os.environ.get("NS_LIVE_MODEL")
        if not nsr or not model:
            self.skipTest("set NS_LIVE_NSR and NS_LIVE_MODEL for opt-in real CPU model test")
        if not editor:
            self.skipTest("requested editor executable was not found")
        nsr = Path(nsr).resolve(strict=True)
        model = Path(model).resolve(strict=True)
        with local_model_server(nsr, model) as port, tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "live_editor.vim"
            script.write_text(
                'set encoding=utf-8\nset nomore\n'
                'execute "source " . fnameescape("integrations/vim/plugin/neural_systems.vim")\n'
                f'let g:neural_systems_port = {port}\n'
                'call setline(1, ["def square(x):", "    return x * END"])\n'
                'call cursor(2, 16)\nlet sourcewin = win_getid()\n'
                'NeuralSystemsComplete\ncall assert_notequal(sourcewin, win_getid())\n'
                'call assert_equal("nofile", &buftype)\n'
                'let offered = join(getline(1,"$"), "\\n")\n'
                'call assert_true(strlen(offered) > 0)\n'
                'NeuralSystemsAccept\ncall assert_equal(sourcewin, win_getid())\n'
                'call assert_equal("def square(x):\\n    return x * " . offered . "END", join(getline(1,"$"), "\\n"))\n'
                'if !empty(v:errors) | for err in v:errors | echom err | endfor | cquit 1 | endif\nqa!\n',
                encoding="utf-8")
            mode = ["--headless", "-u", "NONE"] if neovim else ["-es", "-Nu", "NONE"]
            result = subprocess.run(
                [editor, *mode, "-i", "NONE", "-n", "-V1", "-S", script.as_posix()],
                cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=40)
            self.assertEqual(result.returncode, 0, result.stdout.decode("utf-8", "replace"))

    def test_vim_live_cpu_model(self):
        self.smoke(os.environ.get("NS_TEST_VIM") or shutil.which("vim"), False)

    def test_neovim_live_cpu_model(self):
        self.smoke(os.environ.get("NS_TEST_NVIM") or shutil.which("nvim"), True)

    def async_smoke(self, editor, native):
        nsr = os.environ.get("NS_LIVE_NSR")
        model = os.environ.get("NS_LIVE_MODEL")
        if not nsr or not model:
            self.skipTest("set NS_LIVE_NSR and NS_LIVE_MODEL for opt-in real CPU model test")
        if not editor:
            self.skipTest("requested editor executable was not found")
        with local_model_server(Path(nsr).resolve(strict=True), Path(model).resolve(strict=True)) as port, tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "async_live.vim"
            source = "luafile integrations/neovim/plugin/neural_systems.lua" if native else "source integrations/vim/plugin/neural_systems.vim"
            accept = "NSAccept" if native else "NeuralSystemsAccept"
            script.write_text(
                "set encoding=utf-8\nset nomore\n" + source + "\n"
                f"let g:neural_systems_port = {port}\n"
                'call setline(1, ["def square(x):", "    return x * END"])\n'
                'call cursor(2, 16)\nlet sourcewin=win_getid()\n'
                'NSComplete\n'
                'call assert_notequal(sourcewin,win_getid())\n'
                'for i in range(900)\n'
                '  if get(b:,"neural_systems_ready",0) | break | endif\n'
                '  sleep 20m\n'
                'endfor\n'
                'call assert_true(get(b:,"neural_systems_ready",0))\n'
                'let offered=join(getline(1,"$"),"\\n")\n'
                'call assert_true(strlen(offered)>0)\n'
                f'{accept}\n'
                'call assert_equal(sourcewin,win_getid())\n'
                'call assert_equal("def square(x):\\n    return x * " . offered . "END",join(getline(1,"$"),"\\n"))\n'
                'if !empty(v:errors) | for err in v:errors | echom err | endfor | cquit 1 | endif\nqa!\n',
                encoding="utf-8")
            mode = ["--headless", "-u", "NONE"] if native else ["-es", "-Nu", "NONE"]
            result = subprocess.run(
                [editor, *mode, "-i", "NONE", "-n", "-V1", "-S", script.as_posix()],
                cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=40)
            self.assertEqual(result.returncode, 0, result.stdout.decode("utf-8", "replace"))

    def test_vim_async_live_cpu_model(self):
        self.async_smoke(os.environ.get("NS_TEST_VIM") or shutil.which("vim"), False)

    def test_neovim_lua_live_cpu_model(self):
        self.async_smoke(os.environ.get("NS_TEST_NVIM") or shutil.which("nvim"), True)
