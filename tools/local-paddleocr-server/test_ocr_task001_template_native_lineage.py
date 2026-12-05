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
        with self.assertRaises(ValueError):
            check(state, [copy, b])
        a.observations[2] = replace(a.observations[2])
        with self.assertRaises(ValueError):
            check(state, [a, b])

    def test_ambiguous_or_unobserved_raw_never_gets_bound(self):
        for case in ("conflicting raw", "synthesized endpoint", "tracker-only", "ambiguous support",
                     "wrong shot", "derived raw", "reuse without predecessor"):
            with self.subTest(case=case):
                state, a, b = readings()
                if case == "conflicting raw":
                    a.observations.append(replace(a.observations[2], confidence=.91))
                elif case == "synthesized endpoint":
                    a.observations.pop()
                elif case == "tracker-only":
                    a.observations.pop(3)
                elif case == "ambiguous support":
                    sample = state.support[1][2]
                    state.support[4].append(replace(sample, token=4, predecessor=None))
                elif case == "wrong shot":
                    a.shot_index = 1
                elif case == "derived raw":
                    a.observations[2] = replace(a.observations[2], source="edge_projected")
                else:
                    raw = a.observations[2]
                    native = state.support[1][2]
                    a.observations[2] = replace(raw, source="reuse")
                    state.support[1][2] = replace(native, provenance="reuse", row=state.support[1][1].row)
                drive([a], state)
                with self.assertRaises(ValueError):
                    check(state, [a, b])
                self.assertTrue(state._template_rejected)

    def test_displaced_tracking_substitution_cannot_claim_original(self):
        state, a, b = readings()
        displaced = o.PixelBBox(200, UPPER.y, UPPER.width, UPPER.height)
        a.observations[2] = replace(a.observations[2], bbox=displaced)
        native = state.support[1][2]
        state.support[1][2] = replace(native, row=replace(native.row, bbox=displaced))
        drive([a], state)
        self.assertEqual(a.observations[2].source, "tracker")
        self.assertNotIn(id(a.observations[2]), state._template_lineage[id(a)][1])
        with self.assertRaises(ValueError):
            check(state, [a, b])

    def test_partial_commit_does_not_publish_producer_pairs(self):
        state, a, b = readings()
        actual = o.replace_segment_observations
        with patch.object(o, "replace_segment_observations", side_effect=lambda s, r: actual(s, r[:-1])):
            drive([a], state)
        self.assertFalse(state._template_lineage)
        with self.assertRaises(ValueError):
            check(state, [a, b])

    def test_scope_change_or_competing_owner_still_rejected(self):
        for case in ("lifetime", "competing"):
            state, a, b = readings()
            drive([a], state)
            if case == "lifetime":
                a.last_frame -= 1
                rows = [a, b]
            else:
                rows = [a, b, draft("X", UPPER, 0, 2, number=3)]
            with self.assertRaises(ValueError):
                check(state, rows)


if __name__ == "__main__":
    unittest.main()
