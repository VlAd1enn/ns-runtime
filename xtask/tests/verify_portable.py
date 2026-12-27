"""Smoke-test trusted local release builds. Only the harness uses Python.

Run via xtask verify-release under the GPU 0 guard. No installed model, daemon,
user environment, CUDA toolkit or compiler is required by the executables.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile


def require(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def lsp_frame(message):
    body = json.dumps(message).encode()
    return f"Content-Length: {len(body)}\r\n\r\n".encode() + body


def lsp_responses(data):
    while data:
        header, sep, body = data.partition(b"\r\n\r\n")
        require(sep and header.startswith(b"Content-Length: "), "bad LSP header")
        size = int(header.split(b":", 1)[1])
        require(0 < size <= len(body), "bad LSP frame length")
        yield json.loads(body[:size])
        data = body[size:]


def verify_adapters(run, version):
    client = {"name": "portable-test", "version": version}
    for protocol, params in [
        ("acp", {"protocolVersion": 1}),
        ("mcp", {"protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": client}),
        ("lsp", {"capabilities": {}}),
    ]:
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params}
        if protocol == "lsp":
            messages = [
                init,
                {"jsonrpc": "2.0", "method": "initialized", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "shutdown"},
                {"jsonrpc": "2.0", "method": "exit"},
            ]
            data = run("ns_lsp", stdin=b"".join(map(lsp_frame, messages)))
            reply, shutdown = lsp_responses(data)
            require(shutdown == {"jsonrpc": "2.0", "id": 2, "result": None}, "LSP shutdown failed")
        else:
            reply = json.loads(run("ns_" + protocol, stdin=json.dumps(init).encode() + b"\n"))
        require(reply["jsonrpc"] == "2.0" and reply["id"] == 1 and "error" not in reply,
                protocol + " failed to initialize")
        result = reply["result"]
        info = result["agentInfo" if protocol == "acp" else "serverInfo"]
        require(info["name"] == "neural-systems-" + protocol and info["version"] == version,
                protocol + " identity mismatch")
        if "protocolVersion" in params:
            require(result["protocolVersion"] == params["protocolVersion"], protocol + " revision mismatch")


def serve_health(listener, body):
    # One synthetic loopback response checks the extracted ns -> ns_ipc pair.
    with listener.accept()[0] as peer:
        peer.settimeout(5)
        request = b""
        while b"\r\n\r\n" not in request:
            chunk = peer.recv(4096)
            require(chunk and len(request) < 16384, "invalid IPC request")
            request += chunk
        require(request.startswith(b"GET /health HTTP/1.1\r\n"), "wrong IPC route")
        peer.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\n"
                     + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)


def verify_pipe(directory, run, work, env):
    nonce = secrets.token_hex(12)
    payload = {"nonce": nonce}
    name = "ns-verify-" + nonce
    with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
        listener.bind(("127.0.0.1", 0))
        listener.settimeout(10)
        listener.listen(1)
        upstream = f"127.0.0.1:{listener.getsockname()[1]}"
        command = [directory / "ns_ipc.exe", "--pipe", name, "--upstream", upstream,
                   "--max-connections", "1"]
        bridge = subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE)
        try:
            # ns_ipc flushes this line only after creating the pipe. A probe connection
            # would consume the single permitted request, and the client's three-second
            # open deadline should not include cold bridge startup.
            ready = pool.submit(bridge.stdout.readline, 512).result(timeout=10)
            require(ready.rstrip(b"\r\n") == f"Neural Systems local Windows named pipe bridge ready: {name}".encode(),
                    "named pipe bridge did not signal readiness")
            server = pool.submit(serve_health, listener, json.dumps(payload).encode())
            reply = run("ns", "status", NS_WINDOWS_PIPE=name)
            server.result(timeout=10)
            require(json.loads(reply) == payload, "wrong named pipe response")
            require(bridge.wait(timeout=5) == 0, "named pipe did not shut down cleanly")
        finally:
            if bridge.poll() is None:
                bridge.kill()
                bridge.wait(timeout=5)
            bridge.stdout.close()


def verify_runtime(directory, work, env, version):
    cuda = directory.name == "cuda"

    def run(name, *args, stdin=b"", **extra_env):
        cmd = [directory / (name + ".exe"), *args]
        result = subprocess.run(cmd, input=stdin, env={**env, **extra_env}, cwd=work,
                                capture_output=True, timeout=60, check=False)
        require(result.returncode == 0,
                f"{directory.name} {name} {args} failed ({result.returncode}): {result.stderr[:512]!r}")
        return result.stdout

    for binary in ("nsr", "nst"):
        require(run(binary, "--version").decode().split()[:2] == [binary, version],
                binary + " version mismatch")
    require(b"ns COMMAND" in run("ns", "--help"), "unexpected ns usage")
    require(json.loads(run("ns", "config"))["addr"] == "127.0.0.1:8080", "unexpected ns defaults")
    devices = json.loads(run("nsr", "devices", "--json"))
    require(devices["gpu"]["cuda_backend_status"] == ("VERIFIED" if cuda else "CPU_ONLY_BUILD"),
            "unexpected nsr build or missing GPU")
    # Running outside the extraction directory also verifies sibling nsr lookup.
    flags = ["--json", "--cuda"] if cuda else ["--json"]
    doctor = json.loads(run("ns", "doctor", *flags))
    require(doctor["cpu_ok"] is True and doctor["os"] == "windows" and doctor["arch"] == "x86_64",
            "expected working Windows x64 runtime")
    require(doctor["cuda_compiled"] is cuda and doctor["cuda_ready"] is cuda,
            "wrong backend or CUDA round trip failed")
    training = run("nst", "doctor")
    expected = b"kernels JIT-compiled OK" if cuda else b"Disabled at compile time"
    require(expected in training, "wrong nst backend or initialization failure")
    verify_adapters(run, version)
    verify_pipe(directory, run, work, env)
    print(f"[{directory.name} ZIP] {version} ns -> nsr doctor, devices, nst, ACP/MCP/LSP "
          f"initialization and named pipe loopback passed. CUDA ready: {doctor['cuda_ready']}", flush=True)


def main(root, version):
    windows = Path(os.environ["SystemRoot"])
    env = {"SystemRoot": str(windows), "PATH": os.pathsep.join(map(str, (windows / "System32", windows)))}
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    with tempfile.TemporaryDirectory(dir=root) as work:
        for label in ("cpu", "cuda"):
            verify_runtime(root / label, work, env, version)
        # Keep the DLL out of the parent process so the scratch tree can be removed.
        probe = ("import ctypes, sys\n"
                 "dll = ctypes.CDLL(sys.argv[1])\n"
                 "dll.ns_version.restype = ctypes.c_char_p\n"
                 "print(dll.ns_version().decode('ascii'))")
        actual = subprocess.check_output(
            [sys.executable, "-I", "-B", "-c", probe, root / "sdk/bin/ns_ffi.dll"],
            cwd=work, env=env, timeout=15)
        require(actual.decode().strip() == version, "SDK ABI version mismatch")
        print(f"[SDK ZIP] ns_ffi.dll ns_version() == {version}", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True), sys.argv[2])
