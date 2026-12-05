"""Actual edge coalescer regressions for TASK-001 P1-B3-03."""

from copy import deepcopy
from dataclasses import replace
import unittest

from test_ocr_task001_track_protection import edge, obs, track
import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


META = ocr.VideoMetadata("synthetic.mp4", 640, 360, 30, 11, 11 / 30)
TEXT = "\u6c5f\u5bcc\u8d35"
AT_EDGE = (0, 90, 100, 30)
AWAY = (200, 90, 100, 30)


def pair(boxes=None, *, text=TEXT, missing_whole=(), missing_part=(), single_frame=False):
    if boxes is None:
        boxes = [AT_EDGE] * 7
    first, last = (2, 2) if single_frame else (2, 8)
    whole = track("canonical", TEXT, 0, 10, AT_EDGE, [
        obs(f, AT_EDGE) for f in range(11) if f not in missing_whole
    ], count=11)  # Archived aggregates can survive missing per-frame samples.
    part = track("contained", text, first, last, boxes[0], [
        obs(f, box) for f, box in zip(range(first, last + 1), boxes, strict=True) if f not in missing_part
    ])
    return whole, part


def serialize(rows):
    rows = deepcopy(rows)
    ocr.finalize_motion_tracking(rows, metadata=META, cover_padding_px=8)
    ids = [r.id for r in sorted(rows, key=lambda r: (r.first_frame, r.cover_bbox.y, r.cover_bbox.x))]
    return dict(zip(ids, [ocr.serialize_ocr_timeline_segment(r, META) for r in ocr.renumber_segments(rows)],
                    strict=True))


class ContainedEdgeOwnershipTests(unittest.TestCase):
    def assert_retained(self, rows):
        expected = {r.id: r for r in rows}
        out = edge(deepcopy(rows), META)
        self.assertEqual({r.id for r in out}, set(expected))
        for row in out:
            before = expected[row.id]
            self.assertEqual((row.text, row.first_frame, row.last_frame, row.shot_index),
                             (before.text, before.first_frame, before.last_frame, before.shot_index))
            self.assertEqual(row.observations, before.observations)
        unmerged = deepcopy(rows)
        ocr.stabilize_segment_geometry(unmerged, metadata=META, cover_padding_px=8)
        self.assertEqual(serialize(out), serialize(unmerged))

    def assert_consumed(self, rows):
        whole, _ = rows
        out = edge(deepcopy(rows), META)
        self.assertEqual([r.id for r in out], [whole.id])
        self.assertEqual(out[0].observations, whole.observations)
        self.assertEqual((out[0].first_frame, out[0].last_frame, out[0].text), (0, 10, whole.text))

    def test_p1_single_overlap_followed_by_six_independent_samples(self):
        self.assert_retained(pair([AT_EDGE] + [AWAY] * 6))

    def test_fully_coincident_duplicates_still_coalesce(self):
        self.assert_consumed(pair())
        self.assert_consumed(pair([AT_EDGE], single_frame=True))

    def test_compatible_partial_clipping_still_coalesces(self):
        self.assert_consumed(pair([(0, 91, 36, 28)] * 7, text=TEXT[-2:]))

    def test_conflicting_native_geometry_even_when_boxes_intersect(self):
        self.assert_retained(pair([AT_EDGE] * 6 + [(82, 90, 100, 30)]))

    def test_conflicting_measurements_at_same_frame_are_ambiguous(self):
        whole, part = pair()
        part.observations.insert(2, replace(part.observations[2], bbox=ocr.PixelBBox(*AWAY)))
        self.assert_retained([whole, part])

    def test_competing_distinct_native_owners_are_ambiguous(self):
        shared = "\u6c5f\u5bcc"
        whole, part = pair([(0, 90, 36, 30)] * 7, text=shared)
        whole.text = "\u4e00\u4e8c\u4e09\u56db\u4e94" + shared
        other = track("other", "\u7532\u4e59\u4e19\u4e01\u620a" + shared, 0, 10, AT_EDGE, [
            obs(f, AT_EDGE) for f in range(11)
        ])
        self.assert_retained([whole, part, other])

    def test_sparse_native_coverage_does_not_authorize_consumption(self):
        for label, kwargs in (
            ("missing fragment", {"missing_part": (4, 5, 6, 7, 8)}),
            ("missing canonical", {"missing_whole": (4, 5, 6, 7, 8)}),
            ("missing on both", {"missing_whole": (5,), "missing_part": (5,)}),
        ):
            with self.subTest(label=label):
                self.assert_retained(pair(**kwargs))

    def test_native_remainder_not_overwritten_by_reused_geometry(self):
        whole, part = pair()
        whole.observations[5] = replace(whole.observations[5], source="reuse")
        part.observations[3] = replace(part.observations[3], bbox=ocr.PixelBBox(*AWAY))
        self.assert_retained([whole, part])


if __name__ == "__main__":
    unittest.main()
