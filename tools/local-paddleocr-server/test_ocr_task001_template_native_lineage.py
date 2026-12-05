"""Drive the actual template selector and replacement without source video."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import video_ocr_timeline_v4_smooth_fix3_no_flicker as o
from test_ocr_task001_export_ownership import META, UPPER, check, draft, fresh
from test_ocr_task001_native_track_ownership import readings


class Capture:
    def isOpened(self):
        return True

    def set(self, prop, frame):
        self.next = frame
        return True

    def read(self):
        self.frame = self.next
        self.next += 1
        return True, np.zeros((1, 1), dtype=np.uint8)

    def release(self):
        pass


def drive(rows, state=None, *, matches=None, metadata=META, only=None):
    cap = Capture()
    if matches is None:
        matches = {f: (UPPER, .99) for f in range(1, 7)}

    def match(**kw):
        return matches.get(cap.frame, (kw["predicted"], 0.))

    options = {} if state is None else {"row_visibility": state}
    with patch.object(o.cv2, "VideoCapture", return_value=cap), \
         patch.object(o, "raw_observations_show_motion", return_value=True), \
         patch.object(o, "prefer_raw_observation", return_value=False), \
         patch.object(o, "crop_frame", return_value=np.ones((1, 1))), \
         patch.object(o, "match_template_bbox", side_effect=match):
        o.refine_motion_observations_with_template_tracking(
            video_path=Path("controlled-fixture"), segments=rows if only is None else [only],
            metadata=metadata, match_threshold=.6, **options)


class TemplateLineageTests(unittest.TestCase):
    def test_variant_recurrence_survives_actual_template_producer(self):
        state, a, b = readings()
        check(state, [a, b])
        original = tuple(a.observations)
        drive([a], state)
        self.assertEqual([x.source for x in a.observations], ["ocr", *["ocr_tracker"] * 5])
        self.assertIs(a.observations[0], original[0])
        check(state, [a, b])

    def test_producer_does_not_allow_value_identical_copies(self):
        state, a, b = readings()
        drive([a], state)
        check(state, [a, b])
        copy = replace(a)
        a.observations[2] = replace(a.observations[2])
        for changed in (a, copy):
            with self.assertRaises(ValueError):
                check(state, [changed, b])


if __name__ == "__main__":
    unittest.main()
