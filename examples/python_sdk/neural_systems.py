"""Explicit local ctypes binding to the public Neural Systems C ABI (no work on import).

Use a trusted CPU-only native build. No downloads, implicit library searches,
GPU selection, global process PATH edits, or application-managed borrowed pointers.
"""
from __future__ import annotations

import ctypes as C
import math
import os
from pathlib import Path
import threading

MAX_THREADS = 8
MAX_TOKENS = 1024
MAX_PROMPT_BYTES = 64 * 1024
MAX_RESULT_BYTES = 16 * 1024 * 1024

# C ABI opaque pointer types. The binding never exposes native structure layouts.
class _NcModel(C.Structure):
    pass
class _NcSession(C.Structure):
    pass
class _NcText(C.Structure):
    pass

_ModelPtr = C.POINTER(_NcModel)
_SessionPtr = C.POINTER(_NcSession)
_TextPtr = C.POINTER(_NcText)
_OWNER = object()


class NeuralSystemsError(RuntimeError):
    """Native failure with the immediately captured ABI code and error message."""

    def __init__(self, code: int, message: str):
        self.code = code
        self.message = message
        super().__init__(f"Neural Systems error {code}: {message}")


def _utf8(value: str, field: str, limit: int) -> bytes:
    if not isinstance(value, str) or "\0" in value:
        raise ValueError(f"{field} must be a NUL-free string")
    encoded = value.encode("utf-8", "strict")
    if len(encoded) > limit:
        raise ValueError(f"{field} exceeds {limit} UTF-8 bytes")
    return encoded


def _positive(value: int, limit: int, field: str) -> int:
    if type(value) is not int or not 1 <= value <= limit:
        raise ValueError(f"{field} must be an integer in 1..{limit}")
    return value


def _path(value: os.PathLike | str, field: str, *, file_only: bool) -> Path:
    raw = os.fspath(value)
    _utf8(raw, field, 32 * 1024)
    path = Path(raw).resolve(strict=True)
    if not (path.is_file() or (not file_only and path.is_dir())):
        raise ValueError(f"{field} must identify an existing local file"
                         + (" or directory" if not file_only else ""))
    return path


class Library:
    """Load one explicitly selected trusted native library; no auto-discovery."""

    def __init__(self, library_path: os.PathLike | str, *,
                 windows_dependency_dir: os.PathLike | str | None = None):
        path = _path(library_path, "library", file_only=True)
        if os.name == "nt" and path.suffix.lower() != ".dll":
            raise ValueError("library must be a DLL on Windows")
        if windows_dependency_dir is not None:
            if os.name != "nt":
                raise ValueError("windows_dependency_dir is only supported on Windows")
            directory = _path(windows_dependency_dir, "dependency directory", file_only=False)
            if not directory.is_dir():
                raise ValueError("dependency directory must be a directory")
            # Scope dependency search to DLL loading; do not mutate global PATH.
            with os.add_dll_directory(str(directory)):
                native = C.CDLL(str(path))
        else:
            native = C.CDLL(str(path))

        def signature(name, result, *args):
            fn = getattr(native, name)
            fn.restype = result
            fn.argtypes = list(args)
            return fn

        self._native = native  # Keep code loaded for all owned handle wrappers.
        self._version = signature("ns_version", C.c_char_p)
        self._last_error = signature("ns_last_error", C.c_char_p)
        self._load = signature("ns_model_load", C.c_int32, C.c_char_p, C.c_char_p,
                               C.c_size_t, C.POINTER(_ModelPtr))
        self._free_model = signature("ns_model_free", None, _ModelPtr)
        self._create = signature("ns_session_create", C.c_int32, _ModelPtr,
                                 C.POINTER(_SessionPtr))
        self._reset = signature("ns_session_reset", C.c_int32, _SessionPtr)
        self._generate = signature("ns_session_generate_text", C.c_int32, _SessionPtr,
                                   C.c_char_p, C.c_size_t, C.c_float,
                                   C.POINTER(_TextPtr))
        self._data = signature("ns_text_data", C.c_void_p, _TextPtr, C.POINTER(C.c_size_t))
        self._free_text = signature("ns_text_free", None, _TextPtr)
        self._free_session = signature("ns_session_free", None, _SessionPtr)

    @property
    def version(self) -> str:
        value = self._version()
        if value is None:
            raise RuntimeError("native ABI returned a null version")
        return value.decode("utf-8", "strict")

    def _checked(self, code: int) -> None:
        if code:
            # ABI error belongs to the calling thread; copy before another call.
            message = self._last_error()
            detail = message.decode("utf-8", "replace") if message else "no diagnostic"
            raise NeuralSystemsError(code, detail)

    def load_model(self, weights_path: os.PathLike | str,
                   tokenizer_path: os.PathLike | str | None, *, threads: int = 1) -> Model:
        """Load explicit local weights; pass None only for an embedded/native tokenizer."""
        threads = _positive(threads, MAX_THREADS, "threads")
        weights = _utf8(str(_path(weights_path, "weights", file_only=False)),
                        "weights path", 32 * 1024)
        tokenizer = None if tokenizer_path is None else _utf8(
            str(_path(tokenizer_path, "tokenizer", file_only=True)), "tokenizer path", 32 * 1024)
        out = _ModelPtr()
        self._checked(self._load(weights, tokenizer, threads, C.byref(out)))
        if not out:
            raise RuntimeError("native model load succeeded with a null handle")
        return Model(_OWNER, self, out)


class _Owned:
    """Single native owner. Lock operations against concurrent close on a handle."""
    __slots__ = ("_lib", "_handle", "_lock")

    def __init__(self, owner, library: Library, handle):
        if owner is not _OWNER or not handle:
            raise TypeError("use Library/Model/Session factory methods")
        self._lib = library
        self._lock = threading.RLock()
        self._handle = handle

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._handle is None

    def _require(self):
        if self._handle is None:
            raise RuntimeError(f"{type(self).__name__} is closed")
        return self._handle

    def close(self):
        with self._lock:
            if self._handle is not None:
                handle, self._handle = self._handle, None
                self._free(handle)

    def __enter__(self):
        with self._lock:
            self._require()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        # Context-manager use is deterministic. Finalizer is best effort only.
        try:
            self.close()
        except Exception:
            pass

    def __copy__(self):
        raise TypeError("native handle ownership cannot be copied")

    def __deepcopy__(self, _memo):
        raise TypeError("native handle ownership cannot be copied")

    def __reduce_ex__(self, _protocol):
        raise TypeError("native handles cannot be pickled")


class Model(_Owned):
    """One owned model. A native Session retains its own model reference."""
    __slots__ = ()

    def _free(self, handle):
        self._lib._free_model(handle)

    def session(self) -> Session:
        with self._lock:
            out = _SessionPtr()
            self._lib._checked(self._lib._create(self._require(), C.byref(out)))
            if not out:
                raise RuntimeError("native session creation succeeded with a null handle")
            return Session(_OWNER, self._lib, out)


class Session(_Owned):
    """Owned, serialized session. Generation is bounded and entirely local."""
    __slots__ = ()

    def _free(self, handle):
        self._lib._free_session(handle)

    def reset(self):
        with self._lock:
            self._lib._checked(self._lib._reset(self._require()))

    def generate(self, prompt: str, *, max_tokens: int = 64,
                 temperature: float = 0.0) -> Text:
        encoded = _utf8(prompt, "prompt", MAX_PROMPT_BYTES)
        max_tokens = _positive(max_tokens, MAX_TOKENS, "max_tokens")
        if (type(temperature) not in (int, float)
                or not 0 <= temperature <= 2 or not math.isfinite(temperature)):
            raise ValueError("temperature must be finite and in 0..2")
        with self._lock:
            out = _TextPtr()
            self._lib._checked(self._lib._generate(self._require(), encoded, max_tokens,
                                                   float(temperature), C.byref(out)))
            if not out:
                raise RuntimeError("native generation succeeded with a null text handle")
            return Text(_OWNER, self._lib, out)


class Text(_Owned):
    """Length-delimited owned output; independent of model and session lifetime."""
    __slots__ = ()

    def _free(self, handle):
        self._lib._free_text(handle)

    def bytes(self) -> bytes:
        with self._lock:
            size = C.c_size_t()
            pointer = self._lib._data(self._require(), C.byref(size))
            if size.value > MAX_RESULT_BYTES:
                raise RuntimeError("native output exceeded Python result byte limit")
            if size.value == 0:
                return b""
            if not pointer:
                raise RuntimeError("native text data returned null for nonempty output")
            # Copy by explicit length, not as c_char_p; preserve embedded NUL.
            return C.string_at(pointer, size.value)

    def decode(self) -> str:
        return self.bytes().decode("utf-8", "strict")
