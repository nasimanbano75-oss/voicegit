"""Regression tests that need no GPU, model weights, or web UI."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from voicegit_core import (
    normalize_audio,
    parse_time_range,
    parse_timestamp_seconds,
    segment_is_current,
    segment_signature,
    write_segment_metadata,
)


class TimestampTests(unittest.TestCase):
    def test_supported_formats(self):
        for token, expected in (("8.2", 8.2), ("00:08.2", 8.2), ("01:02:03.5", 3723.5), ("75", 75), (" 90:01 ", 5401)):
            with self.subTest(token=token):
                self.assertEqual(parse_timestamp_seconds(token), expected)

    def test_invalid_timestamps(self):
        for token in ("", "nan", "inf", "-1", "00:75", "01:60:00", "00:-1", ":05", "01:02:03:04", "1e3", "1: 05", "1.5:05", "9" * 400):
            with self.subTest(token=token):
                self.assertIsNone(parse_timestamp_seconds(token))

    def test_range_separators_and_target_duration(self):
        for separator in ("-", "–", "—"):
            self.assertEqual(parse_time_range(f"00:08.2{separator}00:15.0"), 6.8)

    def test_invalid_ranges(self):
        for value in ("", "00:08", "00:08-00:08", "00:09-00:08", "00:00-inf", "-1-2", "00:00-00:75", "1-2-3", "0-0.00001"):
            with self.subTest(value=value):
                self.assertIsNone(parse_time_range(value))


class AudioNormalizationTests(unittest.TestCase):
    def test_peak_and_dc_offset(self):
        source = np.array([2.0, 3.0, 4.0])
        result = normalize_audio(source, -6.0)
        self.assertEqual(result.dtype, np.float32)
        self.assertAlmostEqual(float(np.mean(result)), 0, places=6)
        self.assertAlmostEqual(float(np.max(np.abs(result))), 10 ** (-6 / 20), places=6)
        np.testing.assert_array_equal(source, [2.0, 3.0, 4.0])

    def test_silence_constant_and_empty(self):
        for source in (np.zeros(8), np.full(8, 4.0), np.array([])):
            result = normalize_audio(source)
            self.assertEqual(result.shape, source.shape)
            self.assertTrue(np.all(result == 0))

    def test_nonfinite_and_stereo_rejected(self):
        for source in ([0, math.nan], [math.inf, 0], [-math.inf, 0], [[1, 2], [3, 4]]):
            with self.subTest(source=source), self.assertRaises(ValueError):
                normalize_audio(np.array(source))

    def test_extreme_finite_samples_stay_finite(self):
        for scale in (1e308, 1e-300):
            result = normalize_audio(np.array([-scale, 0, scale]))
            self.assertTrue(np.isfinite(result).all())
            self.assertLessEqual(float(np.max(np.abs(result))), 1.0)

    def test_invalid_target_peak(self):
        for peak in (1.0, math.inf, math.nan):
            with self.subTest(peak=peak), self.assertRaises(ValueError):
                normalize_audio(np.array([0, 1]), peak)


class TakeFreshnessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference = self.root / "reference.wav"
        self.reference.write_bytes(b"first reference recording")
        self.audio = self.root / "take.wav"
        self.audio.write_bytes(b"generated audio")

    def signature(self, **changes):
        settings = dict(text="यह test line है।", mood="calm", exaggeration=0.5, cfg_weight=0.5, reference_paths=(str(self.reference), None, None))
        settings.update(changes)
        return segment_signature(**settings)

    def test_matching_take_reused(self):
        signature = self.signature()
        write_segment_metadata(self.audio, signature)
        self.assertTrue(segment_is_current(self.audio, signature))

    def test_each_synthesis_input_invalidates_old_take(self):
        signature = self.signature()
        write_segment_metadata(self.audio, signature)
        for change in ({"text": "A different line"}, {"mood": "curious"}, {"exaggeration": 0.7}, {"cfg_weight": 0.6}, {"reference_paths": (None, None, None)}):
            with self.subTest(change=change):
                self.assertFalse(segment_is_current(self.audio, self.signature(**change)))

    def test_same_path_new_recording_invalidates_take(self):
        original = self.signature()
        write_segment_metadata(self.audio, original)
        self.reference.write_bytes(b"replacement reference at same path")
        self.assertFalse(segment_is_current(self.audio, self.signature()))

    def test_equivalent_file_content_has_same_signature(self):
        other = self.root / "moved.wav"
        other.write_bytes(self.reference.read_bytes())
        self.assertEqual(self.signature(), self.signature(reference_paths=(str(other), None, None)))

    def test_missing_or_malformed_sidecar_is_stale(self):
        self.assertFalse(segment_is_current(self.audio, self.signature()))
        sidecar = self.audio.with_suffix(".wav.json")
        for text in ("broken", "null", "[]", '{"schema_version": 99}', "{}"):
            sidecar.write_text(text)
            with self.subTest(text=text):
                self.assertFalse(segment_is_current(self.audio, self.signature()))

    def test_missing_audio_is_stale(self):
        self.assertFalse(segment_is_current(None, self.signature()))
        self.assertFalse(segment_is_current(self.root / "missing.wav", self.signature()))
        with self.assertRaises(FileNotFoundError):
            write_segment_metadata(self.root / "missing.wav", self.signature())

    def test_empty_text_and_invalid_settings_rejected(self):
        for changes in ({"text": " "}, {"cfg_weight": math.nan}, {"exaggeration": math.inf}, {"cfg_weight": -0.1}, {"exaggeration": 1.1}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.signature(**changes)

    def test_sidecar_contains_no_script_or_reference_path(self):
        write_segment_metadata(self.audio, self.signature())
        saved = json.loads(self.audio.with_suffix(".wav.json").read_text())
        self.assertEqual(set(saved), {"schema_version", "signature"})


if __name__ == "__main__":
    unittest.main()
