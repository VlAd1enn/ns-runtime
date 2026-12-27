"""Compile and run the external C ABI against an explicitly built Windows DLL.

Uses the deterministic tiny R5M1/R5TK fixture from ns-server/tests/server_e2e.rs.
All fresh files (including copied DLL) are in a private temporary directory.
No Cargo invocation, installation, model downloads, existing model writes or GPU tests.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]


def fixture(directory):
    weights = directory / "tiny.bin"
    tokenizer = directory / "tokenizer.bin"
    # RustAI: one layer, D=32, 2 query and KV heads, Dff=64, vocab=280, context=128.
    # Embeddings + four attention matrices + three MLP matrices + three norms.
    params = 280 * 32 + 4 * 32 * 32 + 3 * 32 * 64 + 3 * 32
    scale = struct.unpack("<f", struct.pack("<f", 0.005))[0]
    with weights.open("xb") as f:
        f.write(b"R5M1")
        f.write(struct.pack("<8I2f", 1, 280, 32, 1, 2, 2, 64, 128, 50000.0, 1e-6))
        for i in range(params):
            f.write(struct.pack("<f", (((i * 13) % 97) - 48) * scale))
    with tokenizer.open("xb") as f:
        f.write(b"R5TK")
        f.write(struct.pack("<4I", 1, 280, 10, 0))
        for b in range(256):
            f.write(struct.pack("<I", 10 + b))
        for spelling in (b"<|pad|>", b"<|bos|>", b"<|eos|>", b"<|system|>", b"<|user|>",
                         b"<|assistant|>", b"<|end|>", b"<|fim_prefix|>", b"<|fim_suffix|>",
                         b"<|fim_middle|>"):
            f.write(struct.pack("<BH", 1, len(spelling)))
            f.write(spelling)
        for b in range(256):
            f.write(struct.pack("<BHB", 0, 1, b))
        for _ in range(266, 280):
            f.write(struct.pack("<BH", 0, 0))
    return weights, tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-dir", required=True, type=Path,
                        help="Directory holding the fresh ns_ffi.dll and libnc_ffi.dll.a")
    parser.add_argument("--gcc", default=shutil.which("gcc"), help="MinGW GCC executable")
    parser.add_argument("--rust-exe", type=Path, help="Optional already-built Rust SDK smoke executable")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("this runner verifies the Windows GNU DLL import; see README for other platforms")
    if not args.gcc:
        parser.error("MinGW GCC must already be installed")
    gcc = Path(args.gcc).resolve(strict=True)
    objdump = gcc.with_name("objdump.exe")
    if not objdump.is_file():
        parser.error("objdump.exe not found next to the selected GCC")
    library = args.library_dir.resolve(strict=True)
    dll = (library / "ns_ffi.dll").resolve(strict=True)
    import_lib = (library / "libnc_ffi.dll.a").resolve(strict=True)
    rust_exe = args.rust_exe.resolve(strict=True) if args.rust_exe else None
    with tempfile.TemporaryDirectory(prefix="ns-sdk-smoke-") as scratch:
        temp = Path(scratch)
        weights, tokenizer = fixture(temp)
        exe = temp / "c_sdk_smoke.exe"
        shutil.copy2(dll, temp / dll.name)
        env = dict(os.environ, PATH=str(gcc.parent) + os.pathsep + os.environ.get("PATH", ""))
        subprocess.run(
            [str(gcc), "-std=c11", "-Wall", "-Wextra", "-Werror",
             "-I", str(REPO / "crates/ns-ffi/include"), str(ROOT / "smoke.c"),
             str(import_lib), "-o", str(exe)], cwd=temp, env=env, check=True, timeout=60)
        imports = subprocess.check_output([str(objdump), "-p", str(exe)], cwd=temp,
                                          env=env, timeout=10).decode("utf-8", "replace")
        if not re.search(r"DLL Name:\s+ns_ffi\.dll\b", imports, re.IGNORECASE):
            raise RuntimeError("consumer did not import ns_ffi.dll (static/incorrect link)")
        print("Verified dynamic ns_ffi.dll import.", flush=True)
        subprocess.run([str(exe), str(weights), str(tokenizer), str(temp / "absent.bin")],
                       cwd=temp, env=env, check=True, timeout=30)
        if rust_exe:
            subprocess.run([str(rust_exe), str(weights), str(tokenizer)],
                           cwd=temp, env=env, check=True, timeout=30)


if __name__ == "__main__":
    main()