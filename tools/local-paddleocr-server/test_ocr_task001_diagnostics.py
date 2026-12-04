import io
import json
from pathlib import Path
import unittest

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr
from diagnostics.task001_trace import Trace, approved_windows, segment_snapshot


class DiagnosticTests(unittest.TestCase):
    def test_exact_window_allowlist(self):
        self.assertEqual(len(approved_windows()), 20)
        self.assertIn(("m11", "32", "39"), approved_windows())
        self.assertNotIn(("m11", "0", "237"), approved_windows())

    def test_snapshot_does_not_alias_mutable_track(self):
        b = ocr.PixelBBox(100, 400, 48, 24)
        track = ocr.SegmentDraft("fake", "old", 0, 10, 11, b, b, 1.8, 2,
                                 observations=[ocr.BBoxObservation(10, b, .9)])
        before = segment_snapshot([track], {10})
        track.text = "new"
        self.assertEqual(before[0]["text"], "old")
        self.assertEqual(before[0]["observations"][0]["frame"], 10)

    def test_all_canonical_bookmarks_resolve(self):
        trace = Trace(io.StringIO(), {10}, ocr.main.__code__.co_filename)
        trace.bookmark(ocr.collect_video_detections, "detections.extend(frame_detections)", "frame_decision")
        trace.bookmark(ocr.run_ocr_on_frame, "filtered = dedupe_detections(filtered, prefer_complete=canonical_captions)", "filter")
        trace.bookmark(ocr.merge_detections, "matched_detection_ids = {id(detection) for _, detection in matches}", "assignment")
        self.assertEqual(len(trace.lines), 3)

    def test_review_fixture_controls_are_distinct(self):
        path = Path(__file__).parent / "fixtures/task001/synthetic_cases.json"
        cases = {c["id"]: c for c in json.loads(path.read_text(encoding="utf-8"))["cases"]}
        self.assertEqual(cases["parallel-names"]["expected_layers"], 2)
        self.assertEqual(cases["name-role"]["expected_layers"], 1)
        self.assertLess(cases["late-comment"]["expected_comment_absent_at"],
                        cases["late-comment"]["comment_frames"][0])
        self.assertEqual(cases["real-gap"]["expected_absent_frames"], [65, 66, 67])
        self.assertEqual(len({x for _, x in cases["moving-overlay"]["keyframes"]}), 3)
        self.assertEqual(len(set(cases["consensus-reuse"]["fresh_frames"])), 2)
