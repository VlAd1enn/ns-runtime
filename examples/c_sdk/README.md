# External C and Rust SDK acceptance smoke

The C consumer checks the actual exported public ABI in `crates/ns-ffi/include/neural_systems.h` from outside Rust. It links through the GNU import library, verifies its PE import table references `ns_ffi.dll`, and loads a private copy of that exact DLL (not an old installed copy). An ephemeral tiny R5M1/R5TK model, with the same architecture and deterministic weight fixture as the server E2E test, gives real native inference without downloading a model or modifying a checkpoint.

It checks:
- version/error accessors, null-pointer guards, invalid UTF-8 paths/prompts, absent model, and cleared output slots on failures;
- model/session creation, session reset, real nonempty owned generation, length-delimited result bytes, and NaN temperature rejection;
- deterministic equality to the legacy fixed-buffer API, including short-buffer failure and terminator;
- bytes remain valid after freeing the model/session, until the separate `ns_text_free`; null free/access is a no-op.

The optional Rust smoke (`crates/ns-runtime/examples/sdk_smoke.rs`) consumes the public Rust `Model`, `RuntimeConfig`, `Session` and `GenerationConfig` API against that same fixture and checks bounded generation and deterministic reset.

## Run on Windows GNU (MinGW)

Use an existing local Rust/GNU toolchain and MinGW GCC. Do not start a parallel compilation or model workload when using the serialized Phase V lane. From the repository root:

```powershell
cargo build --locked -j 1 -p ns-ffi --lib --no-default-features
cargo build --locked -j 1 -p ns-runtime --example sdk_smoke --no-default-features
python -B examples/c_sdk/run_smoke.py --library-dir target/debug --rust-exe target/debug/examples/sdk_smoke.exe
```

If using a custom Cargo target directory, point the runner to its actual fresh artifacts; do not substitute a stale release DLL. The selected `--library-dir` must hold `ns_ffi.dll` and `libnc_ffi.dll.a` from the same build. The optional `--gcc` path specifies an existing MinGW GCC binary, with `objdump.exe` alongside it. The runner compiles with C11 and warnings as errors, checks the dynamic import, and only writes to a new temporary directory removed after the child exits. No Cargo build is launched by the runner itself.

A passing Windows GNU run is not verification of other platforms or language bindings; the test does not measure model quality/speed, load a user model, exercise CUDA, or inspect any inaccessible state.