# C++17 native embedding SDK

The header `crates/nc-ffi/include/neurocore.hpp` is a header-only, move-only RAII adapter to the real C ABI (`neurocore.h`). All model computations and tokenization performed for generation remain native Rust; no compute kernels, framework, or Python runtime are added to the application.

```cpp
#include "neurocore.hpp"
#include <iostream>

int main() {
    auto model = neurocore::Model::load("model.bin", "tokenizer.bin", 1);
    auto session = model.session();
    auto result = session.generate("Explain ownership", {32, 0.0f});
    std::cout << result.bytes() << "\n";
}
```

Include the directory containing both headers and link a **trusted, matching, locally built** native shared or static library. The current C ABI's `nc_version` reports the package version; there is no independent ABI handshake in that release. A CPU-only build is required for CPU-only claims. The optional tokenizer-discovery behavior is requested by an empty tokenizer path.

Ownership: model, session, and result cannot be copied; each can be moved, destroyed, or closed idempotently. Access after close/move throws. A session holds its native model reference; a result is independent of both. `Text::bytes()` returns an owning std::string with length-delimited UTF-8 bytes (embedded NUL preserved). Native errors are copied into `neurocore::Error` with their status code before further ABI calls. Arguments with embedded NUL are rejected rather than truncated. The adapter bounds threads 1..8, prompt bytes 64 KiB, output 1..1024 tokens, finite temperature 0..2; model context and native admission still apply.

Thread-safety: externally synchronize each wrapper instance including moves, accesses, close, and destruction; do not share raw handles. Distinct sessions own isolated generation state and reuse weights; this adapter is not host resource scheduling or a sandbox.

**Not implemented in this ABI**: standalone tokenization, callback streaming, cancellation, wall-clock preemption, remote transport, or independent ABI-version negotiation. Do not treat synchronous `generate` as cancellable or streamed. For local API streaming see the JavaScript SDK.

## Build and Run Smoke Test

```powershell
cargo build --locked -p nc-ffi --lib --no-default-features
python -B examples/cpp_sdk/run_smoke.py --library-dir target/debug
```

The smoke runner compiles with C++17 (`-Wall -Wextra -Werror`) against the freshly built `nc_ffi` library using a tiny generated fixture in a temporary directory.
