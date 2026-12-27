"""External C++17 integration test with a freshly built CPU DLL; no Cargo or downloads."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(ROOT.parent / "c_sdk"))
from run_smoke import fixture  # deterministic native R5M1/R5TK; no model downloads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-dir", required=True, type=Path)
    parser.add_argument("--cxx", default=shutil.which("g++"))
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("this runner checks the actual Windows GNU DLL import")
    if not args.cxx:
        parser.error("an existing MinGW g++ is required")
    cxx = Path(args.cxx).resolve(strict=True)
    objdump = cxx.with_name("objdump.exe").resolve(strict=True)
    library = args.library_dir.resolve(strict=True)
    dll = (library / "nc_ffi.dll").resolve(strict=True)
    import_lib = (library / "libnc_ffi.dll.a").resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="nc-cpp-sdk-smoke-") as directory:
        temp = Path(directory)
        weights, tokenizer = fixture(temp)
        executable = temp / "cpp_sdk_smoke.exe"
        shutil.copy2(dll, temp / dll.name)
        env = dict(os.environ, PATH=str(cxx.parent) + os.pathsep + os.environ.get("PATH", ""))
        print("Native library SHA256:", hashlib.sha256(dll.read_bytes()).hexdigest(), flush=True)
        subprocess.run(
            [str(cxx), "-std=c++17", "-Wall", "-Wextra", "-Wpedantic", "-Werror",
             "-I", str(REPO / "crates/nc-ffi/include"), str(ROOT / "smoke.cpp"),
             str(import_lib), "-o", str(executable)], cwd=temp, env=env, check=True, timeout=60)
        imports = subprocess.check_output([str(objdump), "-p", str(executable)], cwd=temp,
                                          env=env, timeout=10).decode("utf-8", "replace")
        if not re.search(r"DLL Name:\s+nc_ffi\.dll\b", imports, re.IGNORECASE):
            raise RuntimeError("consumer did not dynamically import nc_ffi.dll")
        print("Verified dynamic nc_ffi.dll import.", flush=True)
        subprocess.run([str(executable), str(weights), str(tokenizer), str(temp / "absent.bin")],
                       cwd=temp, env=env, check=True, timeout=30)


if __name__ == "__main__":
    main()
