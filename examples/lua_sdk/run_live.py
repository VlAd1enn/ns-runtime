"""Independent original-model local daemon + actual standalone LuaJIT example.
Run only under the existing exclusive Neural Systems resource guard.
"""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parent


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def health(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        c.request("GET", "/health")
        response = c.getresponse()
        data = response.read(65537)
        assert response.status == 200 and len(data) <= 65536
        return json.loads(data)
    finally:
        c.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("nsr", "model", "tokenizer"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--lua", type=Path, default=Path("/usr/bin/luajit"))
    args = parser.parse_args()
    paths = {k: getattr(args, k).resolve(strict=True) for k in ("nsr", "model", "tokenizer", "lua")}
    assert paths["model"].stat().st_size == 20_119_340
    assert paths["tokenizer"].stat().st_size == 76_951
    assert (os.cpu_count() or 0) >= 4
    before = {k: sha(p) for k, p in paths.items()}
    manifest = {p.name: sha(p) for p in ROOT.glob("*.lua")}
    print(json.dumps({"input_sha256": before, "lua_source_sha256": manifest}), flush=True)
    env = os.environ.copy()
    for key in ("NS_ADDR", "NS_API_KEY", "NS_UNIX_SOCKET", "NS_WINDOWS_PIPE", "LUA_INIT",
                "LUA_INIT_5_1", "LUA_PATH", "LUA_PATH_5_1", "LUA_CPATH", "LUA_CPATH_5_1"):
        env.pop(key, None)
    with tempfile.TemporaryDirectory(prefix="ns-lua-sdk-native-") as name:
        work = Path(name)
        log = work / "daemon.log"
        with log.open("xb") as file:
            command = [str(paths["nsr"]), "serve", str(paths["model"]), "--tokenizer", str(paths["tokenizer"]),
                       "--backend", "cpu-simd", "--threads", "4", "--kv-dtype", "f32",
                       "--host", "127.0.0.1", "--port", "0", "--alias", "lua-5m",
                       "--max-model-sessions", "1", "--max-ctx", "512", "--ram-budget", "256MiB"]
            child = subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                     stdout=file, stderr=subprocess.STDOUT)
            try:
                until = time.monotonic() + 30
                while time.monotonic() < until:
                    match = re.search(r"listening on http://127\.0\.0\.1:(\d+)",
                                      log.read_text(encoding="utf-8", errors="replace"))
                    if match:
                        port = int(match.group(1))
                        break
                    assert child.poll() is None, "native daemon exited"
                    time.sleep(0.1)
                else:
                    raise RuntimeError("native readiness timeout")
                start = health(port)
                assert start["model_loaded"] and start["model_loads_total"] == 1 and start["active_model_sessions"] == 0
                subprocess.run([str(paths["lua"]), "-E", "smoke.lua", str(port)], cwd=ROOT, env=env,
                               check=True, timeout=120)
                final = health(port)
                assert final["model_loads_total"] == 1 and final["active_model_sessions"] == 0
                print(json.dumps({"actual_backend": final["backend"], "actual_model_loads": 1,
                                  "active_leases_final": 0, "daemon_rss_bytes": final["rss_bytes"]}), flush=True)
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait(timeout=5)
                print(log.read_text(encoding="utf-8", errors="replace")[-3000:], flush=True)
    assert {k: sha(p) for k, p in paths.items()} == before, "model/tokenizer/binary changed"
    assert {p.name: sha(p) for p in ROOT.glob("*.lua")} == manifest, "Lua source changed"
    print("actual standalone LuaJIT SDK against original RustAI-5M native daemon PASS, unchanged assets")


if __name__ == "__main__":
    main()
