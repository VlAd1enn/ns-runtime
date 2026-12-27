# Python ctypes SDK

Native Python `ctypes` binding to the Neural Systems C ABI (`ns_ffi`). Requires Python 3.10+ and a locally built `ns_ffi` shared library (`ns_ffi.dll` on Windows, `libns_ffi.so` on Linux, `libns_ffi.dylib` on macOS). No third-party Python packages are required.

```powershell
cargo build --locked -p ns-ffi --lib --no-default-features
$env:NS_PYTHON_SDK_LIBRARY = (Resolve-Path target/debug/ns_ffi.dll).Path
python -B -m unittest discover -s examples/python_sdk/tests -p "test_binding.py" -v
```

On Linux use `libns_ffi.so`; on macOS use `libns_ffi.dylib`. Optional `NS_PYTHON_SDK_DLL_DEPENDENCIES` on Windows can specify a directory with native dependency DLLs.

From the repository root:

```python
from examples.python_sdk.neural_systems import Library

sdk = Library(r"target/debug/ns_ffi.dll")
with sdk.load_model(r"path/to/model.nsm", r"path/to/tokenizer.bin", threads=1) as model:
    with model.session() as session:
        with session.generate("Hello", max_tokens=32, temperature=0.0) as text:
            print(text.decode())
```

Pass `None` for the tokenizer path when loading formats with an embedded tokenizer (such as GGUF or SafeTensors model directories). Handles close deterministically via context managers or idempotent `close()`. Each handle serializes concurrent accesses and rejects copy/pickle.

The wrapper enforces safe input bounds: threads `1..8` (default `1`), max tokens `1..1024`, prompt UTF-8 bytes up to `64 KiB`, and finite temperature `0..2` (`0` = greedy). `NeuralSystemsError` exposes the exact native status code and diagnostic message.
