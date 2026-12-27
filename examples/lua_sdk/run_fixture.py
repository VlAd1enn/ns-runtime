"""Independent bounded HTTP fixture for standalone LuaJIT SDK (no model)."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import threading

ROOT = Path(__file__).resolve().parent
TEXT = "hé🚀"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lua", type=Path, default=Path("/usr/bin/luajit"))
    args = parser.parse_args()
    lua = args.lua.resolve(strict=True)
    state = {"next": 0, "sessions": {}, "active": {}, "redirect_followed": False, "failures": []}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, body, status=200):
            raw = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.close_connection = True

        def stream(self, events):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                for event in events:
                    payload = event if isinstance(event, str) else json.dumps(event, ensure_ascii=False)
                    wire = ("data: " + payload + "\r\n\r\n").encode()
                    # Exercise fragmentation, including multi-byte UTF-8.
                    for start in range(0, len(wire), 3):
                        self.wfile.write(wire[start:start + 3])
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass

        def guarded(self, fn):
            try:
                assert self.headers["Authorization"] == "Bearer fixture-key"
                fn()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                state["failures"].append(repr(exc))
                self.close_connection = True

        def create(self, turns):
            state["next"] += 1
            sid = f"s-{state['next']}"
            state["sessions"][sid] = list(turns)
            self.reply({"id": sid, "object": "session"}, 201)

        def get(self):
            if self.path == "/v1/models":
                self.reply({"object": "list", "data": [{"id": "fixture", "object": "model"}]})
            elif self.path == "/health":
                self.reply({"runtime": "neural_systems", "backend": "fixture", "model_loaded": True,
                            "active_model_sessions": len(state["sessions"]), "model_loads_total": 1})
            elif self.path == "/v1/sessions":
                self.reply({"object": "list", "data": [{"id": s, "object": "session"} for s in state["sessions"]]})
            elif self.path == "/unexpected-redirect":
                state["redirect_followed"] = True
                self.reply({})
            else:
                sid, action = self.path.removeprefix("/v1/sessions/").split("/")
                assert action == "snapshot"
                self.reply({"format": "ns-session-history-v1", "turns": state["sessions"][sid]})

        def post(self):
            n = int(self.headers["Content-Length"])
            assert 0 < n <= 65536
            body = json.loads(self.rfile.read(n))
            if self.path == "/v1/sessions":
                assert body == {}
                self.create([])
                return
            if self.path == "/v1/sessions/restore":
                assert body["format"] == "ns-session-history-v1"
                self.create(body["turns"])
                return
            if self.path.startswith("/v1/sessions/"):
                sid, action = self.path.removeprefix("/v1/sessions/").split("/")
                turns = state["sessions"][sid]
                if action == "cancel":
                    assert body == {}
                    active = state["active"].pop(sid, None)
                    if active is not None:
                        active.set()
                    self.reply({"id": sid, "cancelled": active is not None})
                    return
                assert action in ("turn", "stream") and 1 <= body["max_tokens"] <= 512
                if action == "stream" and body["prompt"] == "abort-active":
                    # Deterministic local fixture: hold a pending turn until the
                    # explicit cancel route is called after client-side abort.
                    # This is NOT a native model cancellation latency test.
                    event = threading.Event()
                    state["active"][sid] = event
                    self.stream([{"id": sid, "object": "session.turn.chunk",
                                  "choices": [{"delta": {"content": "first"}}]}])
                    assert event.wait(timeout=10), "explicit cancellation route not invoked"
                    return
                turns.append({"user": body["prompt"], "assistant": TEXT})
                result = {"id": sid, "text": TEXT, "turns": len(turns),
                          "usage": {"prompt_tokens": 64, "completion_tokens": 4,
                                    "reused_prefix_tokens": 0, "prefilled_suffix_tokens": 64}}
                if action == "turn":
                    self.reply(result)
                else:
                    self.stream([{"id": sid, "object": "session.turn.chunk",
                                  "choices": [{"delta": {"content": chunk}}]} for chunk in ("hé", "🚀")]
                                + [{"object": "session.turn.result", "choices": [], "result": result}, "[DONE]"])
                return
            chat = self.path == "/v1/chat/completions"
            assert chat or self.path == "/v1/completions"
            assert body["model"] == "fixture" and 1 <= body["max_tokens"] <= 1024
            if chat:
                assert body["messages"] == [{"role": "user", "content": 'UTF-8 🚀 and "quotes"'}]
            prompt = body.get("prompt")
            if prompt == "reject":
                self.reply({"error": {"code": "fixture_refusal", "message": "refused"}}, 429)
                return
            if prompt == "redirect":
                self.send_response(302)
                self.send_header("Location", "/unexpected-redirect")
                self.send_header("Connection", "close")
                self.send_header("Content-Length", "0")
                self.end_headers()
                self.close_connection = True
                return
            if body["stream"]:
                object_name = "chat.completion.chunk" if chat else "text_completion"
                def event(text, reason):
                    fields = {"delta": {"content": text}} if chat else {"text": text}
                    return {"object": object_name, "id": "generation", "model": "fixture",
                            "choices": [{"index": 0, "finish_reason": reason, **fields}]}
                items = [event("hé", None), event("🚀", None), event("", "length"), "[DONE]"]
                if prompt == "truncated":
                    items.pop()
                if prompt == "malformed":
                    items = ["{not-json", "[DONE]"]
                self.stream(items)
            else:
                fields = {"message": {"role": "assistant", "content": TEXT}} if chat else {"text": TEXT}
                self.reply({"object": "chat.completion" if chat else "text_completion",
                            "id": "generation", "model": "fixture",
                            "choices": [{"index": 0, "finish_reason": "length", **fields}],
                            "usage": {"prompt_tokens": 64, "completion_tokens": 4, "total_tokens": 68}})

        def delete(self):
            sid = self.path.removeprefix("/v1/sessions/")
            assert state["sessions"].pop(sid) is not None
            self.reply({"id": sid, "deleted": True})

        def do_GET(self): self.guarded(self.get)
        def do_POST(self): self.guarded(self.post)
        def do_DELETE(self): self.guarded(self.delete)
        def log_message(self, *_): pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            subprocess.run([str(lua), "-E", "contracts.lua", str(server.server_port)], cwd=ROOT, timeout=60, check=True)
            assert not state["sessions"] and not state["active"] and not state["redirect_followed"] and not state["failures"], state
        finally:
            server.shutdown()
            worker.join(timeout=3)


if __name__ == "__main__":
    main()
