"""Bounded stdin/stdout adapter for nsr's loopback-only completion API."""
import argparse
import http.client
import json
import os
import queue
import sys
import threading

MAX_CONTEXT = 8192
MAX_RESPONSE = 65536
MAX_TEXT = 4096
DEADLINE = 15
MAX_WIRE = MAX_RESPONSE * 4


def local_headers(accept, *, post=False):
    """Only explicit editor credentials for the configured trusted loopback port."""
    headers = {"Accept": accept}
    if post:
        headers["Content-Type"] = "application/json"
    key = os.environ.get("NS_EDITOR_API_KEY")
    if key is not None:
        # Match the native CLI's visible ASCII bearer contract, but do not
        # implicitly forward a general NS_API_KEY from the editor environment.
        if not 1 <= len(key) <= 4096 or any(not 33 <= ord(c) <= 126 for c in key):
            raise ValueError("NS_EDITOR_API_KEY must be 1..4096 visible ASCII characters")
        headers["Authorization"] = "Bearer " + key
    return headers


def complete(prompt, port):
    if not 1 <= port <= 65535:
        raise ValueError("invalid loopback port")
    if not prompt or len(prompt.encode("utf-8")) > MAX_CONTEXT:
        raise ValueError("empty or oversized context")
    body = json.dumps({"prompt": prompt, "stream": False, "temperature": 0.0,
                       "max_tokens": 64}).encode("utf-8")
    # Numeric loopback only; http.client has no proxy discovery or redirects.
    headers = local_headers("application/json", post=True)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=DEADLINE)
    try:
        conn.request("POST", "/v1/completions", body, headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("local server returned HTTP %d" % response.status)
        raw = response.read(MAX_RESPONSE + 1)
        if len(raw) > MAX_RESPONSE:
            raise ValueError("oversized response")
        try:
            text = json.loads(raw)["choices"][0]["text"]
        except (ValueError, KeyError, TypeError, IndexError, UnicodeError):
            raise ValueError("invalid completion response") from None
        if not isinstance(text, str) or not text or len(text.encode("utf-8")) > MAX_TEXT:
            raise ValueError("empty or oversized completion")
        if any((ord(c) < 32 and c not in "\r\n\t") or ord(c) == 127 for c in text):
            raise ValueError("unsupported control characters")
        return text.replace("\r\n", "\n").replace("\r", "\n")
    finally:
        conn.close()


def valid_text(text):
    if not isinstance(text, str) or any(
        (ord(c) < 32 and c not in "\r\n\t") or ord(c) == 127 for c in text
    ):
        raise ValueError("invalid generated text")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def request_stream(prompt, port, emit):
    """Translate the daemon's bounded completion SSE into JSON-lines events.

    Only '[DONE]' after a normal finish permits acceptance; partial output
    remains preview-only. Killing this helper closes its loopback socket.
    """
    if not 1 <= port <= 65535:
        raise ValueError("invalid loopback port")
    if not isinstance(prompt, str) or not prompt or len(prompt.encode("utf-8")) > MAX_CONTEXT:
        raise ValueError("empty or oversized context")
    body = json.dumps({"prompt": prompt, "stream": True, "temperature": 0.0,
                       "max_tokens": 64}).encode("utf-8")
    headers = local_headers("text/event-stream", post=True)
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=DEADLINE)
    total = 0
    raw_text_bytes = 0
    text = ""
    previous_cr = False
    finished = False
    try:
        conn.request("POST", "/v1/completions", body, headers)
        response = conn.getresponse()
        if response.status != 200 or not response.getheader("Content-Type", "").lower().startswith("text/event-stream"):
            raise ValueError("invalid streaming response")
        # The local daemon emits one data line per event. Reject unexpected
        # multiline/oversized frames rather than concatenate unbounded input.
        while total <= MAX_WIRE:
            line = response.readline(MAX_RESPONSE + 1)
            total += len(line)
            if not line or len(line) > MAX_RESPONSE or total > MAX_WIRE:
                raise ValueError("incomplete or oversized event stream")
            line = line.rstrip(b"\r\n")
            if not line:
                continue
            if not line.startswith(b"data: "):
                raise ValueError("unexpected stream frame")
            payload = line[6:]
            if payload == b"[DONE]":
                if not finished or not text:
                    raise ValueError("incomplete or empty completion")
                emit({"event": "done", "text": text})
                return
            value = json.loads(payload)
            if not isinstance(value, dict) or "error" in value:
                raise ValueError("server streaming error")
            choices = value.get("choices")
            if not isinstance(choices, list):
                raise ValueError("malformed stream choices")
            if not choices:  # final usage metadata only
                continue
            if len(choices) != 1 or not isinstance(choices[0], dict) or finished:
                raise ValueError("unexpected stream choice")
            choice = choices[0]
            raw_chunk = choice.get("text", "")
            chunk = valid_text(raw_chunk)
            raw_text_bytes += len(raw_chunk.encode("utf-8"))
            if raw_text_bytes > MAX_TEXT:
                raise ValueError("oversized completion")
            # A CR has already emitted a canonical LF. If a subsequent raw
            # chunk starts with LF, it completes the same CRLF rather than
            # adding a second newline. Empty chunks preserve this boundary.
            if raw_chunk:
                if previous_cr and raw_chunk.startswith("\n"):
                    chunk = chunk[1:]
                previous_cr = raw_chunk.endswith("\r")
            text += chunk
            if chunk:
                emit({"event": "delta", "text": chunk})
            reason = choice.get("finish_reason")
            if reason is not None:
                if reason not in ("stop", "length"):
                    raise ValueError("unsuccessful completion")
                finished = True
        raise ValueError("oversized event stream")
    finally:
        conn.close()


def status(port):
    if not 1 <= port <= 65535:
        raise ValueError("invalid loopback port")
    headers = local_headers("application/json")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=DEADLINE)
    try:
        conn.request("GET", "/health", headers=headers)
        response = conn.getresponse()
        if response.status != 200:
            raise ValueError("local server health unavailable")
        raw = response.read(MAX_RESPONSE + 1)
        if len(raw) > MAX_RESPONSE:
            raise ValueError("oversized health response")
        value = json.loads(raw)
        if not isinstance(value, dict) or value.get("runtime") != "neural_systems":
            raise ValueError("not a Neural Systems health response")
        fields = ("status", "version", "model", "model_loaded", "backend", "ready",
                  "active_requests", "queued_inference", "active_model_sessions")
        return valid_text("\n".join(f"{key}: {value[key]}" for key in fields if key in value))[:MAX_TEXT]
    finally:
        conn.close()


def emit_event(value):
    # Each event is a single escaped JSON line; no editor command can be emitted.
    print(json.dumps(value, ensure_ascii=True), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    raw = sys.stdin.buffer.read(MAX_CONTEXT * 6 + 257)
    if len(raw) > MAX_CONTEXT * 6 + 256:
        raise ValueError("oversized input")
    prompt = json.loads(raw)
    if not isinstance(prompt, (str, dict)):
        raise ValueError("invalid prompt")
    result = queue.Queue(maxsize=1)

    def invoke():
        try:
            if isinstance(prompt, str):
                result.put((True, complete(prompt, args.port)))
            elif prompt.get("mode") == "status":
                emit_event({"event": "done", "text": status(args.port)})
                result.put((True, None))
            elif prompt.get("mode") == "stream":
                request_stream(prompt.get("prompt"), args.port, emit_event)
                result.put((True, None))
            else:
                raise ValueError("invalid operation")
        except (OSError, ValueError, http.client.HTTPException) as exc:
            result.put((False, str(exc) if isinstance(exc, ValueError) else "loopback request failed"))

    threading.Thread(target=invoke, daemon=True).start()
    try:
        ok, value = result.get(timeout=DEADLINE)
    except queue.Empty:
        raise ValueError("local server timed out") from None
    if not ok:
        raise ValueError(value)
    if value is not None:
        print(json.dumps({"text": value}, ensure_ascii=True))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError):
        # Do not echo user input, server body, or credentials into editor logs.
        print("Neural Systems: completion unavailable; check local server and limits.", file=sys.stderr)
        sys.exit(1)
