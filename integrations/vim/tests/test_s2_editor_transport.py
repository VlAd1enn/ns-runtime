"""S2 black-box regressions for the actual shared Vim/Neovim helper.

Ephemeral numeric loopback fixtures, synthetic keys, no editor config, model,
external network, inherited real API keys, or Cargo invocation.
"""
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


HELPER = Path(__file__).resolve().parents[1] / "client.py"
EDITOR_KEY = "dummy-s2-editor-key!~"
NATIVE_KEY = "dummy-s2-native-key!~"
WRONG_KEY = "dummy-s2-wrong-key!~"
PRIVATE_ERROR = "dummy-private-daemon-error"
MAX_TEXT = 4096
REQUESTS = (
    "prompt",  # Legacy synchronous completion
    {"mode": "stream", "prompt": "prompt"},
    {"mode": "status"},
)


@contextlib.contextmanager
def fixture(chunks=("a", "b"), *, key=None, redirect=None, finish=True):
    """Record only safe request labels and whether the synthetic auth matched."""
    accepted = []
    calls = []
    failures = []

    class Server(http.server.ThreadingHTTPServer):
        def get_request(self):
            sock, address = super().get_request()
            accepted.append(True)
            sock.settimeout(3)
            return sock, address

        def handle_error(self, *_):
            failures.append(True)

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, body, content_type, status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            if redirect is not None:
                self.send_header("Location", redirect)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def json_reply(self, value, status=200):
            self.reply(json.dumps(value).encode(), "application/json", status)

        def authorize(self):
            expected = [] if key is None else ["Bearer " + key]
            good = self.headers.get_all("Authorization", []) == expected
            calls.append((self.command, self.path, good))
            if not good:
                self.json_reply({"error": PRIVATE_ERROR}, 401)
                return False
            if redirect is not None:
                self.json_reply({"error": PRIVATE_ERROR}, 307)
                return False
            return True

        def do_GET(self):
            if self.authorize():
                self.json_reply({"runtime": "neural_systems", "model": "fixture", "ready": True})

        def do_POST(self):
            size = int(self.headers["Content-Length"])
            if not 0 <= size <= 8192:
                self.json_reply({"error": PRIVATE_ERROR}, 400)
                return
            body = json.loads(self.rfile.read(size))
            if not self.authorize():
                return
            if not body["stream"]:
                self.json_reply({"choices": [{"text": "".join(chunks)}]})
                return
            rows = [
                {"choices": [{"text": chunk, "finish_reason": None}]} for chunk in chunks
            ]
            if finish:
                rows.append({"choices": [{"text": "", "finish_reason": "stop"}]})
                rows.append({"choices": [], "usage": {"completion_tokens": len(chunks)}})
            sse = "".join("data: " + json.dumps(row) + "\n\n" for row in rows)
            if finish:
                sse += "data: [DONE]\n\n"
            self.reply(sse.encode(), "text/event-stream")

    with Server(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01})
        thread.start()
        try:
            yield server.server_port, accepted, calls
        finally:
            server.shutdown()
            thread.join()
    if failures:
        raise AssertionError("loopback fixture handler failed")


def child_env(*, editor_key=None, native_key=None):
    env = os.environ.copy()
    # Do not let any real credentials inherited from the user's session enter
    # these fixtures. Both values below are supplied only by the test.
    env.pop("NS_EDITOR_API_KEY", None)
    env.pop("NS_API_KEY", None)
    if editor_key is not None:
        env["NS_EDITOR_API_KEY"] = editor_key
    if native_key is not None:
        env["NS_API_KEY"] = native_key
    return env


def run_helper(port, request, *, editor_key=None, native_key=None):
    return subprocess.run(
        [sys.executable, "-I", "-B", str(HELPER), "--port", str(port)],
        input=json.dumps(request).encode(),
        env=child_env(editor_key=editor_key, native_key=native_key),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=8,
    )


class EditorTransportS2Tests(unittest.TestCase):
    def events(self, result):
        self.assertEqual(result.returncode, 0)
        self.assertFalse(result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines()]

    def assert_rejected(self, result, *, allow_partial=False):
        self.assertEqual(result.returncode, 1)
        if allow_partial:
            self.assertTrue(all(json.loads(line)["event"] == "delta"
                                for line in result.stdout.splitlines()))
        else:
            self.assertFalse(result.stdout)
        # Exact generic stderr: no echoed server body, prompt or auth value.
        self.assertEqual(result.stderr.decode().strip(),
                         "Neural Systems: completion unavailable; check local server and limits.")

    def test_sse_matches_complete_at_every_split_and_empty_delta(self):
        raw = "a\r\nb\r\r\nc\n\rd\r\n\r\n\u00e9\tend\r"
        expected = raw.replace("\r\n", "\n").replace("\r", "\n")
        # Every two-part split, including empties, and single-character deltas.
        partitions = [(raw[:i], "", raw[i:]) for i in range(len(raw) + 1)]
        partitions.append(tuple(raw))
        for chunks in partitions:
            with self.subTest(chunks=chunks), fixture(chunks) as (port, _, calls):
                sync = self.events(run_helper(port, REQUESTS[0]))
                stream = self.events(run_helper(port, REQUESTS[1]))
                self.assertEqual(sync, [{"text": expected}])
                self.assertEqual(stream[-1], {"event": "done", "text": expected})
                self.assertTrue(all(e["event"] == "delta" for e in stream[:-1]))
                self.assertEqual("".join(e["text"] for e in stream[:-1]), expected)
                self.assertEqual(calls, [("POST", "/v1/completions", True)] * 2)

    def test_raw_utf8_limit_consistent_for_sync_and_stream(self):
        # Even CRLF bytes elided during canonicalization consume the same
        # wire-text budget as the nonstreaming path.
        exact = ("\u00e9" * ((MAX_TEXT - 2) // 2), "\r", "\n")
        with fixture(exact) as (port, _, _):
            sync = self.events(run_helper(port, REQUESTS[0]))
            stream = self.events(run_helper(port, REQUESTS[1]))
            self.assertEqual(sync[0]["text"], stream[-1]["text"])
        with fixture(exact + ("!",)) as (port, _, _):
            self.assert_rejected(run_helper(port, REQUESTS[0]))
            self.assert_rejected(run_helper(port, REQUESTS[1]), allow_partial=True)

    def test_incomplete_stream_has_no_acceptance_marker(self):
        with fixture(("x\r", "", "\ny"), finish=False) as (port, _, _):
            self.assert_rejected(run_helper(port, REQUESTS[1]), allow_partial=True)

    def test_opt_in_visible_ascii_bearer_on_all_three_modes(self):
        valid_keys = (EDITOR_KEY, "!", "~" * 4096)
        for key in valid_keys:
            with self.subTest(length=len(key)), fixture(key=key) as (port, accepted, calls):
                for req in REQUESTS:
                    self.events(run_helper(port, req, editor_key=key, native_key=NATIVE_KEY))
                self.assertEqual(len(accepted), 3)
                self.assertEqual(calls, [
                    ("POST", "/v1/completions", True),
                    ("POST", "/v1/completions", True),
                    ("GET", "/health", True),
                ])

    def test_no_implicit_native_key_and_401_is_fail_closed(self):
        # Historical unauthenticated use remains identical; native CLI
        # credentials alone are deliberately not forwarded by editors.
        with fixture() as (port, _, calls):
            for native_key in (None, NATIVE_KEY):
                for req in REQUESTS:
                    self.events(run_helper(port, req, native_key=native_key))
            self.assertEqual(len(calls), 6)
            self.assertTrue(all(ok for _, _, ok in calls))
        with fixture(key=EDITOR_KEY) as (port, _, calls):
            for req in REQUESTS:
                self.assert_rejected(run_helper(port, req, native_key=EDITOR_KEY))
                self.assert_rejected(run_helper(port, req, editor_key=WRONG_KEY))
            self.assertEqual(len(calls), 6)
            self.assertTrue(all(not ok for _, _, ok in calls))

    def test_malformed_editor_keys_reject_before_connecting(self):
        bad_keys = ("", "a b", "a\t", "a\r\nb", "\u007f", "\u00e9", "x" * 4097)
        with fixture() as (port, accepted, calls):
            for i, key in enumerate(bad_keys):
                for req in REQUESTS:
                    with self.subTest(case=i, mode=type(req).__name__):
                        self.assert_rejected(run_helper(port, req, editor_key=key))
            self.assertFalse(accepted)
            self.assertFalse(calls)

    def test_authenticated_headless_vim_accept_and_status(self):
        editor = os.environ.get("NS_TEST_VIM") or shutil.which("vim")
        if not editor:
            self.skipTest("requested Vim not installed")
        with fixture(("X\r", "", "\nY"), key=EDITOR_KEY) as (port, _, calls):
            with tempfile.TemporaryDirectory(prefix="ns-s2-vim-") as tmp:
                script = Path(tmp) / "auth.vim"
                script.write_text(
                    'set encoding=utf-8\nset nomore\n'
                    'source integrations/vim/plugin/neural_systems.vim\n'
                    f'let g:neural_systems_port = {port}\n'
                    'function! WaitForReady() abort\n'
                    '  for i in range(250)\n'
                    '    if get(b:,"neural_systems_ready",0) | return 1 | endif\n'
                    '    sleep 20m\n'
                    '  endfor\n'
                    '  return 0\n'
                    'endfunction\n'
                    'call setline(1, ["alpha","beforeAFTER"])\n'
                    'call cursor(2,7)\nlet sourcewin=win_getid()\n'
                    'NeuralSystemsComplete\n'
                    'call assert_notequal(sourcewin, win_getid())\n'
                    'call assert_equal(["X","Y"],getline(1,"$"))\n'
                    'close\n'
                    'call assert_equal(["alpha","beforeAFTER"],getline(1,"$"))\n'
                    'NSComplete\n'
                    'call assert_true(WaitForReady())\n'
                    'call assert_equal(["X","Y"],getline(1,"$"))\n'
                    'NeuralSystemsAccept\n'
                    'call assert_equal(sourcewin,win_getid())\n'
                    'call assert_equal(["alpha","beforeX","YAFTER"],getline(1,"$"))\n'
                    'NSStatus\ncall assert_true(WaitForReady())\n'
                    'call assert_match("model: fixture",join(getline(1,"$")," "))\n'
                    'close\n'
                    'if !empty(v:errors) | cquit 1 | endif\nqa!\n',
                    encoding="utf-8",
                )
                result = subprocess.run(
                    [editor, "-es", "-Nu", "NONE", "-i", "NONE", "-n", "-S", script.as_posix()],
                    cwd=HELPER.parents[2],
                    env=child_env(editor_key=EDITOR_KEY, native_key=NATIVE_KEY),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=30,
                )
                self.assertEqual(result.returncode, 0)
                self.assertNotIn(EDITOR_KEY.encode(), result.stdout)
                self.assertNotIn(NATIVE_KEY.encode(), result.stdout)
            self.assertEqual(calls, [
                ("POST", "/v1/completions", True),
                ("POST", "/v1/completions", True),
                ("GET", "/health", True),
            ])

    def test_auth_never_follows_redirect_to_another_loopback_port(self):
        with fixture() as (other, accepted, other_calls):
            destination = "http://127.0.0.1:%d/redirected" % other
            with fixture(key=EDITOR_KEY, redirect=destination) as (port, _, calls):
                for req in REQUESTS:
                    self.assert_rejected(run_helper(port, req, editor_key=EDITOR_KEY))
                self.assertEqual(len(calls), 3)
                self.assertTrue(all(ok for _, _, ok in calls))
            self.assertFalse(accepted)
            self.assertFalse(other_calls)


if __name__ == "__main__":
    unittest.main()
