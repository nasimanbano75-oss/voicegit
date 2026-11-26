"""Exercise real UI wiring/audio I/O with a mocked speech backend, not real TTS."""

import contextlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np


UI_AVAILABLE = all(importlib.util.find_spec(name) is not None for name in ("gradio", "soundfile", "pydub"))


@unittest.skipUnless(UI_AVAILABLE, "Install requirements-ui-test.txt for UI/audio integration tests")
class AppIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # These stubs deliberately exclude inference and resampling. Tests use
        # generated sine waves already at the target sample rate.
        import gradio  # Import the real framework before installing backend stubs.
        torch = types.ModuleType("torch")
        torch.cuda = types.SimpleNamespace(is_available=lambda: False)
        torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
        torch.Tensor = type("MockTensor", (), {})
        torch.inference_mode = contextlib.nullcontext
        cls.backend_patch = patch.dict(sys.modules, {"torch": torch, "torchaudio": types.ModuleType("torchaudio")})
        cls.backend_patch.start()
        cls.addClassCleanup(cls.backend_patch.stop)
        path = Path(__file__).resolve().parents[1] / "app.py"
        spec = importlib.util.spec_from_file_location("voicegit_test_app", path)
        cls.app = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.app)
        cls.demo = cls.app.build_ui()
        cls.addClassCleanup(cls.demo.close)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        segments, refs = root / "segments", root / "refs"
        segments.mkdir()
        refs.mkdir()
        paths = patch.multiple(self.app, OUTPUT_DIR=root, SEGMENTS_DIR=segments, REF_CACHE_DIR=refs)
        paths.start()
        self.addCleanup(paths.stop)
        self.reference = root / "reference.wav"
        self.wave = (0.2 * np.sin(2 * np.pi * 220 * np.arange(24000) / 24000)).astype(np.float32)
        self.app.sf.write(str(self.reference), self.wave, 24000)
        synthesis_patch = patch.object(self.app.ENGINE, "synthesize", return_value=(self.wave, 24000))
        self.synthesis = synthesis_patch.start()
        self.addCleanup(synthesis_patch.stop)

    def callback(self, name):
        return next(fn for fn in self.demo.fns.values() if getattr(fn.fn, "__name__", "") == name)

    def batch_values(self):
        values = [component.value for component in self.callback("_runner").inputs]
        values[1] = str(self.reference)
        return values

    def test_real_ui_reset_output_contract(self):
        callback = self.callback("reset_sample_script")
        result = callback.fn()
        self.assertEqual(len(result), len(callback.outputs))
        self.assertIsNone(result[-2])
        self.assertEqual(result[-1], [])

    def test_batch_reuses_unchanged_and_regenerates_one_edited_line(self):
        batch = self.callback("_runner")
        values = self.batch_values()
        result = batch.fn(*values)
        self.assertEqual(len(result), len(batch.outputs))
        self.assertEqual(self.synthesis.call_count, 5)
        values[74:84] = result[10:20]  # canonical paths, separate from player cache
        values[84:94] = result[20:30]
        unchanged = batch.fn(*values)
        self.assertEqual(self.synthesis.call_count, 5)
        self.assertEqual(result[10:20], unchanged[10:20])
        values[14] = "यह नई line है।"
        with self.assertRaises(self.app.gr.Error):
            self.callback("_stitch_only").fn(*values[:-10])
        edited = batch.fn(*values)
        self.assertEqual(self.synthesis.call_count, 6)
        self.assertNotEqual(edited[10], result[10])
        self.assertEqual(edited[11:20], result[11:20])

    def test_blank_text_rejects_before_generating_other_segments(self):
        values = self.batch_values()
        values[15] = " "
        with self.assertRaises(self.app.gr.Error):
            self.callback("_runner").fn(*values)
        self.synthesis.assert_not_called()

    def test_target_and_pause_changes_reuse_audio_and_apply_exact_pause(self):
        batch = self.callback("_runner")
        values = self.batch_values()
        first = batch.fn(*values)
        values[74:84], values[84:94] = first[10:20], first[20:30]
        values[4] = "00:00-00:02"
        values[64:74] = [0.1] * 10
        second = batch.fn(*values)
        self.assertEqual(self.synthesis.call_count, 5)
        self.assertIn("Target: 2.00s", second[20])
        info = self.app.sf.info(second[-3])
        self.assertEqual(info.frames, 5 * 24000 + 4 * 2400)
        self.assertNotEqual(first[-3], second[-3])

    def test_prepared_references_are_unique_and_silence_is_rejected(self):
        first, _ = self.app.prepare_reference_audio(str(self.reference), "ref_calm")
        second, _ = self.app.prepare_reference_audio(str(self.reference), "ref_calm")
        self.assertNotEqual(first, second)
        self.assertTrue(Path(first).is_file())
        self.assertTrue(Path(second).is_file())
        self.app.sf.write(str(self.reference), np.zeros(24000), 24000)
        invalid, message = self.app.prepare_reference_audio(str(self.reference), "ref_calm")
        self.assertIsNone(invalid)
        self.assertIn("silent", message.lower())


if __name__ == "__main__":
    unittest.main()
