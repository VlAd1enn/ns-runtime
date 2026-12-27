"""Launch a freshly built native ncr server on an ephemeral loopback port and exercise Node.
No package install, network egress, model download, or external server use.
"""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "c_sdk"))
from run_smoke import fixture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ncr", required=True, type=Path, help="freshly built server-enabled CPU binary")
    parser.add_argument("--node", default=shutil.which("node"))
    args = parser.parse_args()
    if not args.node:
        parser.error("Node 18+ must already be installed")
    node = Path(args.node).resolve(strict=True)
    ncr = args.ncr.resolve(strict=True)
    print("Native ncr SHA256:", hashlib.sha256(ncr.read_bytes()).hexdigest(), flush=True)
    with tempfile.TemporaryDirectory(prefix="nc-js-sdk-smoke-") as directory:
        temp = Path(directory)
        weights, tokenizer = fixture(temp)
        logs = temp / "server.log"
        with logs.open("xb") as log:
            server = subprocess.Popen(
                [str(ncr), "serve", str(weights), "--tokenizer", str(tokenizer),
                 "--backend", "cpu-scalar", "--threads", "1",
                 "--host", "127.0.0.1", "--port", "0", "--alias", "tiny-sdk"],
                cwd=temp, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 20
                while time.monotonic() < deadline:
                    current = logs.read_text(encoding="utf-8", errors="replace")
                    match = re.search(r"listening on http://127\.0\.0\.1:(\d+)\b", current)
                    if match:
                        port = int(match.group(1))
                        if not port:
                            raise RuntimeError("native server announced invalid port")
                        break
                    if server.poll() is not None:
                        raise RuntimeError(f"server exited before listening: {server.returncode}: {current}")
                    time.sleep(0.1)
                else:
                    raise RuntimeError("native server failed to announce its loopback port")
                subprocess.run([str(node), str(ROOT / "smoke.mjs"), f"http://127.0.0.1:{port}"],
                               cwd=temp, timeout=60, check=True)
            finally:
                # The owned fixture server is the only process we terminate.
                if server.poll() is None:
                    server.terminate()
                    try:
                        server.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        server.kill()
                        server.wait(timeout=5)
                print(logs.read_text(encoding="utf-8", errors="replace"), flush=True)


if __name__ == "__main__":
    main()
