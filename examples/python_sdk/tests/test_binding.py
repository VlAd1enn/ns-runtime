"""Actual ABI smoke. No model downloads, GPU, implicit library load or Cargo invocation."""
import copy
import os
from pathlib import Path
import pickle
import tempfile
import unittest

from examples.c_sdk.run_smoke import fixture
from examples.python_sdk.neural_systems import Library, NeuralSystemsError


class BindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        library = os.environ.get("NS_PYTHON_SDK_LIBRARY")
        if not library:
            raise RuntimeError("NS_PYTHON_SDK_LIBRARY must explicitly select a fresh CPU native library")
        cls.lib = Library(Path(library),
                          windows_dependency_dir=os.environ.get("NS_PYTHON_SDK_DLL_DEPENDENCIES"))
        cls.temp = tempfile.TemporaryDirectory(prefix="ns-python-sdk-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.weights, cls.tokenizer = fixture(cls.root)

    def nonempty(self, session):
        for prompt in ("hi", "hello world", "Explain Rust."):
            session.reset()
            text = session.generate(prompt, max_tokens=4)
            if text.bytes():
                return prompt, text
            text.close()
        self.fail("native fixture produced no nonempty output")

    def test_native_generation_reset_and_independent_text_lifetime(self):
        self.assertTrue(self.lib.version)
        with self.lib.load_model(self.weights, self.tokenizer, threads=1) as model:
            with model.session() as session:
                prompt, result = self.nonempty(session)
                self.addCleanup(result.close)
                previous = result.bytes()
                self.assertEqual(result.decode().encode("utf-8"), previous)
                session.reset()
                with session.generate(prompt, max_tokens=4) as again:
                    self.assertEqual(again.bytes(), previous)
            self.assertTrue(session.closed)
        self.assertTrue(model.closed)
        # Native owned bytes stay valid beyond model/session lifetime.
        self.assertEqual(result.bytes(), previous)
        result.close()
        result.close()
        self.assertTrue(result.closed)
        with self.assertRaises(RuntimeError):
            result.bytes()

    def test_single_owner_and_session_survives_model_handle_close(self):
        model = self.lib.load_model(self.weights, self.tokenizer, threads=1)
        self.addCleanup(model.close)
        session = model.session()
        self.addCleanup(session.close)
        for obj in (model, session):
            with self.assertRaises(TypeError):
                copy.copy(obj)
            with self.assertRaises(TypeError):
                copy.deepcopy(obj)
            with self.assertRaises(TypeError):
                pickle.dumps(obj)
        model.close()
        with self.assertRaises(RuntimeError):
            model.session()
        with session:
            _, result = self.nonempty(session)
            with result:
                self.assertTrue(result.bytes())
                with self.assertRaises(TypeError):
                    copy.copy(result)
        session.close()
        with self.assertRaises(RuntimeError):
            session.reset()
        with self.assertRaises(RuntimeError):
            session.generate("closed")

    def test_request_limits_and_actual_native_error(self):
        for bad in (0, 9, True, 2.5):
            with self.assertRaises(ValueError):
                self.lib.load_model(self.weights, self.tokenizer, threads=bad)
        invalid = self.root / "not-a-model.bin"
        with invalid.open("xb") as f:
            f.write(b"not-a-model")
        with self.assertRaises(NeuralSystemsError) as err:
            self.lib.load_model(invalid, self.tokenizer, threads=1)
        self.assertEqual(err.exception.code, -3)
        self.assertTrue(err.exception.message)
        with self.lib.load_model(self.weights, self.tokenizer) as model, model.session() as session:
            for prompt in ("a\0b", "é" * 32769):
                with self.assertRaises(ValueError):
                    session.generate(prompt)
            for tokens in (0, 1025, True, -1):
                with self.assertRaises(ValueError):
                    session.generate("hello", max_tokens=tokens)
            for temperature in (float("nan"), float("inf"), -0.5, 2.01, True, 10**400):
                with self.assertRaises(ValueError):
                    session.generate("hello", temperature=temperature)
            # Errors were rejected before changing generation state.
            _, out = self.nonempty(session)
            with out:
                self.assertTrue(out.bytes())

    def test_context_manager_cleanup_on_exception(self):
        with self.lib.load_model(self.weights, self.tokenizer) as model:
            session = model.session()
            with self.assertRaisesRegex(RuntimeError, "caller failure"):
                with session:
                    _, out = self.nonempty(session)
                    with out:
                        raise RuntimeError("caller failure")
            self.assertTrue(out.closed)
            self.assertTrue(session.closed)


if __name__ == "__main__":
    unittest.main()
