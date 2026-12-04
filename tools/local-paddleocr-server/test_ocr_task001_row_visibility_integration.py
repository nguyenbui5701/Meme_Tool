"""Synthetic media/model inputs; the actual canonical CLI and downstream run."""

from contextlib import ExitStack
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr
from test_ocr_frame_reader import Capture
from test_ocr_task001_row_visibility import UPPER, LOWER, preblock


TOTAL = 24
ONSET = 8
MIX = 10
SPLIT_WITNESS = tuple(preblock(1546)[i] for i in (1, 2))
GROUP_WITNESS = tuple(preblock(1548)[i] for i in (1, 2))
FIXTURE_ARGS = (
    "--ocr-scale", "1.0", "--sample-step-frames", "1", "--no-rotated-label-recovery", "--no-small-text-roi-pass",
    "--no-bridge-missing-text-gaps", "--no-motion-template-tracking", "--min-region-contrast", "0",
)


def run_fixture(readings, changed, *, tracking="keyframes", extra=()):
    geometry = (1440, 1080)
    frames = []
    for f in range(TOTAL):
        level = 60 + 4 * sum(point <= f for point in changed)
        pixels = np.full((geometry[1], geometry[0], 3), level, np.uint8)
        pixels[-1, -1] = f  # Sent to the mocked OCR, outside the caption region.
        frames.append(pixels)
    capture = Capture(frames)
    calls = []
    trace = {}

    def recognize(rgb, *, cls):
        f = int(rgb[-1, -1, 0])
        calls.append(f)
        return [[(d.polygon, (d.text, d.confidence)) for d in readings(f)]]

    def watch(name):
        original = getattr(ocr, name)

        def observed(*args, **kwargs):
            output = original(*args, **kwargs)
            if name == "group_nearby_multiline_blocks":
                trace.setdefault(name, []).append([(d.frame, d.text, d.bbox) for d in output])
            elif name == "collect_video_detections":
                trace[name] = [(d.frame, d.text, d.source, d.bbox) for d in output[0]]
            else:
                trace[name] = [(d.text, d.first_frame, d.last_frame, d.anchor_bbox) for d in output]
            return output
        return observed

    with TemporaryDirectory() as temp, ExitStack() as setup:
        source = Path(temp) / "synthetic.mp4"
        source.touch()
        output = Path(temp) / "timeline.json"
        metadata = ocr.VideoMetadata(source.name, *geometry, 30, TOTAL, TOTAL / 30)
        setup.enter_context(patch.object(sys, "argv", [
            "ocr", str(source), "--output", str(output), "--tracking-mode", tracking,
            "--motion-profile", "smooth", *FIXTURE_ARGS, *extra,
        ]))
        model = SimpleNamespace(ocr=recognize)
        setup.enter_context(patch.dict(sys.modules, {"paddleocr": SimpleNamespace(PaddleOCR=lambda **_: model)}))
        setup.enter_context(patch.object(ocr, "read_video_metadata", return_value=metadata))
        setup.enter_context(patch.object(ocr.cv2, "VideoCapture", return_value=capture))
        setup.enter_context(patch("sys.stdout", io.StringIO()))
        for stage in ("group_nearby_multiline_blocks", "collect_video_detections", "merge_detections",
                      "coalesce_canonical_caption_layouts", "coalesce_persistent_static_overlays",
                      "trim_multiline_child_duplicates"):
            setup.enter_context(patch.object(ocr, stage, side_effect=watch(stage)))
        status = ocr.main()
        if status != 0:
            raise AssertionError(f"Canonical CLI exited {status}")
        timeline = json.loads(output.read_text(encoding="utf-8"))
    return timeline, calls, trace


def late_group(frame):
    if frame < ONSET:
        return SPLIT_WITNESS[:1]
    return SPLIT_WITNESS if frame < MIX else GROUP_WITNESS


def active_rows(timeline, frame):
    return sorted(row for d in timeline["segments"]
                  if d["first_visible_frame"] <= frame <= d["last_visible_frame"]
                  for row in d["text"].splitlines())


class RowVisibilityIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.timeline, cls.calls, cls.trace = run_fixture(late_group, (ONSET, MIX, 16))

    def test_archived_geometry_reaches_proposed_group_and_actual_reuse(self):
        proposals = self.trace["group_nearby_multiline_blocks"]
        self.assertEqual([t for f, t, _ in next(items for items in proposals if items[0][0] == ONSET)],
                         [UPPER, LOWER])
        self.assertEqual([t for f, t, _ in next(items for items in proposals if items[0][0] == MIX)],
                         [UPPER + "\n" + LOWER])
        self.assertEqual(self.calls, [0, 3, ONSET, MIX, 16])
        collected = self.trace["collect_video_detections"]
        self.assertTrue(any(f == MIX + 1 and src == "reuse" for f, _, src, _ in collected))

    def test_late_row_never_takes_the_established_rows_lifetime_or_bbox(self):
        timeline = self.timeline
        for f in range(TOTAL):
            expected = [UPPER] if f < ONSET else sorted((UPPER, LOWER))
            self.assertEqual(active_rows(timeline, f), expected, f"active rows at {f}")
        segments = {segment["text"]: segment for segment in timeline["segments"]}
        self.assertEqual(set(segments), {UPPER, LOWER})
        self.assertEqual((segments[UPPER]["first_visible_frame"], segments[UPPER]["last_visible_frame"]),
                         (0, TOTAL - 1))
        self.assertEqual((segments[LOWER]["first_visible_frame"], segments[LOWER]["last_visible_frame"]),
                         (ONSET, TOTAL - 1))
        self.assertLess(segments[UPPER]["text_bbox"]["y"] + segments[UPPER]["text_bbox"]["height"],
                        segments[LOWER]["text_bbox"]["y"])

    def test_coextensive_layout_remains_one_translation_unit(self):
        timeline, calls, _ = run_fixture(lambda _: GROUP_WITNESS, (MIX, 16))
        self.assertEqual(calls, [0, 3, MIX, 16])
        self.assertEqual([(d["text"], d["first_visible_frame"], d["last_visible_frame"])
                          for d in timeline["segments"]], [(UPPER + "\n" + LOWER, 0, TOTAL - 1)])

    def test_canonical_run_is_deterministic(self):
        other, calls, _ = run_fixture(late_group, (ONSET, MIX, 16))
        self.assertEqual(other, self.timeline)
        self.assertEqual(calls, self.calls)


if __name__ == "__main__":
    unittest.main()
