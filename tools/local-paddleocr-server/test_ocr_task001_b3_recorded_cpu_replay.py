"""Qualification checks for the bounded recorded-input replay adapter."""

from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import cv2
from diagnostics import task001_b3_recorded_cpu_replay as replay
import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


SYNTHETIC = """def main():
    if canonical_captions:
        detections = repair_contextual_name_role_rows(detections)
    segments = merge_detections(detections)
    if args.enabled:
        refine_motion_observations_with_template_tracking(segments)
    if row_visibility:
        row_visibility.validate(segments, None)
"""


class RecordedCPUReplayTests(unittest.TestCase):
    def test_identity_mismatch_stops_before_opening_bundle(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "substitute.zip"
            p.write_bytes(b"not the pinned evidence")
            with self.assertRaisesRegex(ValueError, "bundle SHA256"):
                replay.bundle(p, "runtime")

    def test_decoder_rejects_invalid_seek_and_sequential_boundary(self):
        raw = Mock()
        raw.set.return_value = True
        raw.get.return_value = replay.LAST - 1
        pixels = SimpleNamespace(shape=(1080, 1920, 3))
        raw.read.return_value = (True, pixels)
        cap = replay.BoundedCapture(raw, Mock(), lambda: "synthetic")
        for index in (None, replay.FIRST - 1, replay.LAST, replay.FIRST + .25):
            with self.assertRaises(ValueError):
                cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        raw.set.assert_not_called()
        with self.assertRaises(ValueError):
            cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, replay.LAST - 1)
        self.assertIs(cap.read()[1], pixels)
        with self.assertRaises(ValueError):
            cap.read()
        raw.read.assert_called_once_with()

    def test_wrong_decoder_position_stops_before_read(self):
        raw = Mock()
        raw.set.return_value = True
        raw.get.return_value = replay.FIRST - 1
        cap = replay.BoundedCapture(raw, Mock(), lambda: "synthetic")
        cap.set(cv2.CAP_PROP_POS_FRAMES, replay.FIRST)
        with self.assertRaisesRegex(ValueError, "logical decoder position"):
            cap.read()
        raw.read.assert_not_called()

    def test_actual_statement_order_snapshots_and_exception_identity(self):
        supplied = [{"text": "native"}]
        failure = RuntimeError("deliberate downstream failure")
        for fail in (False, True):
            calls, snapshots = [], []

            def repair(rows):
                calls.append("repair")
                self.assertIs(rows, supplied)
                return deepcopy(rows)

            def merge(rows):
                calls.append("merge")
                return rows

            def refine(rows):
                calls.append("refine")
                if fail:
                    raise failure
                rows[0]["text"] = "tracked"

            with TemporaryDirectory() as tmp:
                source = Path(tmp) / "canonical.py"
                source.write_text(SYNTHETIC, encoding="utf8")
                code, _ = replay.stage_program(source)
            module = SimpleNamespace(cv2=SimpleNamespace(VideoCapture=object()),
                                     repair_contextual_name_role_rows=repair, merge_detections=merge,
                                     refine_motion_observations_with_template_tracking=refine)
            original = module.cv2.VideoCapture
            args = dict(detections=supplied, canonical_captions=True, args=SimpleNamespace(enabled=True),
                        _capture_factory=lambda _: Mock())
            sink = lambda _, **event: snapshots.append(event)
            if fail:
                with self.assertRaises(RuntimeError) as raised:
                    replay.run_stages(module, code, args, sink, lambda *_: None)
                self.assertIs(raised.exception, failure)
            else:
                result = replay.run_stages(module, code, args, sink, lambda *_: None)
                self.assertEqual(result, [{"text": "tracked"}])
                self.assertEqual(snapshots[3]["rows"], [{"text": "native"}])
            self.assertEqual(supplied, [{"text": "native"}])
            self.assertEqual(calls, ["repair", "merge", "refine"])
            self.assertIs(module.cv2.VideoCapture, original)

    def test_transitive_inference_calls_and_model_imports_are_forbidden(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "canonical.py"
            source.write_text(SYNTHETIC + "\ndef merge_detections(rows):\n    return engine.ocr(rows)\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Forbidden downstream call"):
                replay.stage_program(source)
        original = tuple(sys.meta_path)
        with replay.block_models(Mock()):
            with self.assertRaisesRegex(RuntimeError, "Forbidden model/GPU import"):
                __import__("paddleocr")
        self.assertEqual(tuple(sys.meta_path), original)

    def test_real_canonical_slice_has_all_four_pixel_paths_and_no_ocr(self):
        _, graph = replay.stage_program(Path(ocr.__file__))
        self.assertTrue({"bridge_missing_text_gaps", "coalesce_pixel_verified_reveals",
                         "bridge_verified_stationary_dropouts", "refine_motion_observations_with_template_tracking"}
                        <= set(graph))
        self.assertFalse(replay.UNSAFE_CALLS & set(graph))
