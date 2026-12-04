"""Adversarial B2R2-C witness tests. No video, GPU or OCR dependencies."""

from dataclasses import asdict, replace
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from diagnostics import task001_row_evidence as shadow
from diagnostics import task001_row_evidence_capture as cap


def scope(frame, *, shot=1, window="one", run="test-run", source=cap.SOURCE_SHA256):
    return cap.Scope(run, window, source, shot, frame)


def capture(frame, *, complete=True, rows=(0, 1), bounds=(640, 360)):
    items = tuple(shadow.RowObservation("upper" if i == 0 else "lower", (100, 50 + 36*i, 130, 28),
                                        (), .95, "ocr", frame.event_ref(i)) for i in rows)
    return shadow.FrameObservation(frame.frame, frame.shot, items, complete, bounds=bounds)


class ScopedReviewTests(unittest.TestCase):
    def setUp(self):
        self.at = scope(2)
        self.history = shadow.RowHistory(self.at.history_key, history_frames=5)
        self.frames = {}
        self.crops = {}
        for f in range(3):
            s = scope(f)
            full = cap.ImageRef(s, "parent", "parent", (0, 0, 640, 360))
            crop = cap.ImageRef(s, "parent", "child", (60, 30, 210, 120))
            self.frames[s] = full
            self.crops[crop.key] = crop
            self.history.observe(capture(s, complete=f != 0, rows=(0,) if f == 0 else (0, 1)))
        self.gate = cap.EvidenceGate(self.history, self.frames, self.crops)
        self.upper, self.lower = cap.EventRef(self.at, 0), cap.EventRef(self.at, 1)

    def review(self, at=None, *, kind="common_layout", rows=None):
        at = at or self.at
        crop = next(c for c in self.crops.values() if c.scope == at)
        return cap.Review(kind, at, crop.key, (self.upper, self.lower) if rows is None else rows,
                          "review-1", "external-test-reviewer", "Reviewed image evidence")

    def test_verified_review_is_external_and_no_witness_remains_unknown(self):
        self.assertEqual(self.gate.membership(self.upper, self.lower).status, shadow.Membership.UNKNOWN)
        self.assertEqual(self.gate.membership(self.upper, self.lower, (self.review(),)).status,
                         shadow.Membership.SAME_SUPPORTED)

    def test_refs_from_wrong_frame_shot_window_run_or_source_are_rejected(self):
        for wrong in (scope(1), scope(2, shot=2), scope(2, window="two"),
                      scope(2, run="other"), scope(2, source="other-source")):
            with self.subTest(scope=wrong):
                self.assertNotEqual(wrong.event_ref(1), self.at.event_ref(1))
                bad = self.review(rows=(self.upper, cap.EventRef(wrong, 1)))
                self.assertEqual(self.gate.membership(self.upper, self.lower, (bad,)).status,
                                 shadow.Membership.UNKNOWN)

    def test_stale_refs_cannot_be_reused_after_eviction(self):
        for f in range(3, 9):
            self.history.observe(capture(scope(f)))
        self.assertNotIn(2, [r.frame for r in self.history.records])
        self.assertEqual(self.gate.membership(self.upper, self.lower, (self.review(),)).reasons,
                         ("unresolved_scoped_pair",))
        self.assertNotEqual(scope(8).event_ref(1), self.at.event_ref(1))

    def test_duplicate_and_conflicting_reviews_cannot_promote_membership(self):
        good = self.review()
        contrary = replace(good, review_id="review-2", kind="distinct_anchors")
        for reviews in ((good, good), (good, replace(good, review_id="copied")), (good, contrary),
                        (replace(good, rows=(self.upper, self.upper)),),
                        (replace(good, reviewer=" "),)):
            self.assertEqual(self.gate.membership(self.upper, self.lower, reviews).status,
                             shadow.Membership.UNKNOWN)

    def test_wrong_parent_crop_or_uncovered_row_cannot_qualify(self):
        wrong = self.review(at=scope(1))
        self.assertEqual(self.gate.membership(self.upper, self.lower,
                         (replace(self.review(), crop_id=wrong.crop_id),)).status, shadow.Membership.UNKNOWN)
        for bad in (cap.ImageRef(self.at, "not-parent", "child", (60, 30, 210, 120)),
                    cap.ImageRef(self.at, "parent", "small", (90, 40, 150, 40))):
            self.crops[bad.key] = bad
            self.assertEqual(self.gate.membership(self.upper, self.lower,
                             (replace(self.review(), crop_id=bad.key),)).status, shadow.Membership.UNKNOWN)

    def test_visibility_keeps_partial_unknown_and_requires_scoped_absence(self):
        previous = scope(0)
        self.assertEqual(self.gate.visibility(self.lower, previous), shadow.Visibility.UNKNOWN)
        self.assertEqual(self.gate.visibility(self.lower, self.at), shadow.Visibility.OBSERVED)
        review = self.review(previous, kind="absence", rows=(self.lower,))
        self.assertEqual(self.gate.visibility(self.lower, previous, (review,)), shadow.Visibility.VERIFIED_ABSENT)
        self.assertEqual(self.gate.visibility(self.lower, previous, (review, review)), shadow.Visibility.UNKNOWN)
        self.assertEqual(self.gate.visibility(self.lower, previous, (replace(review, observation=" "),)),
                         shadow.Visibility.UNKNOWN)
        self.assertEqual(self.gate.visibility(self.lower, scope(3), (review,)), shadow.Visibility.UNKNOWN)

    def test_conflicting_absence_and_observation_yield_unknown(self):
        contradictory = self.review(kind="absence", rows=(self.lower,))
        self.assertEqual(self.gate.visibility(self.lower, self.at, (contradictory,)), shadow.Visibility.UNKNOWN)

    def test_source_bounds_apply_to_box_and_polygon(self):
        for changes in ({"bbox": (-1, 10, 10, 10)}, {"bbox": (630, 10, 14, 10)},
                        {"bbox": (10, float("nan"), 5, 5)},
                        {"polygon": ((10, -1), (20, -1), (20, 10), (10, 10))}):
            obs = replace(capture(scope(0)).rows[0], **changes)
            h = shadow.RowHistory(self.at.history_key)
            row, = h.observe(replace(capture(scope(0)), rows=(obs,))).rows
            self.assertIsNone(row.token)
            self.assertFalse(row.recognition_vote)
            self.assertEqual(row.reason, "invalid_geometry")

    def test_stationary_independent_and_staged_reveal_share_unknown(self):
        h = shadow.RowHistory(self.at.history_key, history_frames=5)
        for f in range(3):
            h.observe(capture(scope(f), complete=f != 0, rows=(0,) if f == 0 else (0, 1)))
        other = cap.EvidenceGate(h, self.frames, self.crops)
        self.assertEqual(h.records, self.history.records)
        self.assertEqual(other.membership(self.upper, self.lower), self.gate.membership(self.upper, self.lower))
        self.assertEqual(other.membership(self.upper, self.lower).status, shadow.Membership.UNKNOWN)

    def test_matching_hash_alone_cannot_rebind_crop_to_wrong_parent_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (1440, 1080), "black").save(root / "full.png")
            Image.new("RGB", (16, 16), "white").save(root / "crop.png")
            s = cap.Scope(cap.ARCHIVES["trace"], "one", cap.SOURCE_SHA256, None, 2)
            sha = cap.digest((root / "full.png").read_bytes())
            full = cap.ImageRef(s, sha, sha, (0, 0, 1440, 1080))
            crop = cap.ImageRef(s, sha, cap.digest((root / "crop.png").read_bytes()), (10, 10, 16, 16))
            manifest = {"source_sha256": cap.SOURCE_SHA256, "archive_sha256": cap.ARCHIVES,
                        "source": {"time_base": "1/15360"}, "frames": {"2": {
                            "scope": asdict(s), "coordinate_space": "source_pixels", "pts": 1024,
                            "trace_line": None, "images": [
                                {**asdict(full), "path": "full.png", "id": full.key, "kind": "frame"},
                                {**asdict(crop), "path": "crop.png", "id": crop.key, "kind": "context"},
                            ]}}}
            with patch.object(cap, "WINDOWS", (("test", "one", 2, 2, (10, 10, 16, 16)),)):
                with self.assertRaisesRegex(ValueError, "Crop pixels"):
                    cap.verify_images(root, manifest, {})

    def test_forged_capture_manifest_is_rejected_before_reading_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pin = cap.digest(b'{"original": true}')
            (root / "capture.json").write_bytes(b'{"original": false}')
            with self.assertRaisesRegex(ValueError, "independently pinned"):
                cap.audit(root, {}, capture_sha256=pin)


if __name__ == "__main__":
    unittest.main()
