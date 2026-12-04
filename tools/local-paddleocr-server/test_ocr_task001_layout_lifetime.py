import unittest
from collections import Counter
from copy import deepcopy

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


META = ocr.VideoMetadata("synthetic.mp4", 640, 360, 30, 300, 10)
A = "\u5c0f\u7070\u7070\u7a81\u7136"
B = "\u8dd1\u8fdb\u6765\u627e\u6211"
C = "\u5929\u7a7a\u4e0b\u96e8\u4e86"
PARENT = A + "\n" + B
TOP = ocr.PixelBBox(130, 72, 230, 28)
BOTTOM = ocr.PixelBBox(145, 108, 200, 28)
FULL = ocr.PixelBBox(120, 70, 260, 70)


def segment(name, text, start, end, bbox, *, frames=None, reuse_after=None,
            source="ocr", dx=0, shot=0, confidence=.95):
    observations = [
        ocr.BBoxObservation(
            f, ocr.PixelBBox(bbox.x + f * dx, bbox.y, bbox.width, bbox.height),
            confidence, "reuse" if reuse_after is not None and f > reuse_after else source,
        )
        for f in (range(start, end + 1) if frames is None else frames)
    ]
    track = ocr.SegmentDraft(
        name, text, shot, start, end, bbox, bbox,
        sum(obs.confidence for obs in observations), len(observations), source,
        [obs.bbox for obs in observations], observations,
    )
    ocr.stabilize_segment_geometry([track], metadata=META, cover_padding_px=8)
    return track


def staged_reveal():
    return [
        segment("a", A, 10, 15, TOP),
        segment("b", B, 14, 15, BOTTOM),
        segment("parent", PARENT, 16, 19, FULL),
    ]


def alternating(*, dx=0, reuse=False, child_frames=None):
    return [
        segment("before", PARENT, 0, 1, FULL, confidence=.95, dx=dx,
                reuse_after=0 if reuse else None),
        segment("a", A, 2, 4, TOP, confidence=.94, dx=dx, frames=child_frames,
                reuse_after=2 if reuse else None),
        segment("b", B, 2, 4, BOTTOM, confidence=.93, dx=dx,
                reuse_after=2 if reuse else None),
        segment("after", PARENT, 5, 7, ocr.PixelBBox(121, 70, 260, 70),
                confidence=.96, dx=dx, reuse_after=5 if reuse else None),
    ]


def run_layout(tracks, preserve_membership=True):
    return ocr.coalesce_canonical_caption_layouts(
        tracks, metadata=META, cover_padding_px=8,
        preserve_membership=preserve_membership,
    )


def active_rows(tracks, frame):
    return Counter(row for track in tracks if track.first_frame <= frame <= track.last_frame
                   for row in track.text.splitlines())


class LayoutLifetimeTests(unittest.TestCase):
    def assert_preserved(self, tracks):
        original = deepcopy(tracks)
        result = run_layout(tracks)
        for frame in range(min(t.first_frame for t in original),
                           max(t.last_frame for t in original) + 1):
            self.assertEqual(active_rows(result, frame), active_rows(original, frame),
                             f"active rows at frame {frame}")
        self.assertEqual({t.id: t for t in result}, {t.id: t for t in original})

    def assert_joined(self, tracks, end):
        original = deepcopy(tracks)
        result = run_layout(tracks)
        self.assertEqual([(t.text, t.first_frame, t.last_frame) for t in result],
                         [(PARENT, 0, end)])
        track = result[0]
        self.assertEqual([o.frame for o in track.observations], list(range(end + 1)))
        for frame in range(end + 1):
            self.assertEqual(active_rows(result, frame), active_rows(original, frame))
        direct = {obs.frame: obs for t in original if t.text == PARENT for obs in t.observations}
        for obs in track.observations:
            if obs.frame in direct:
                self.assertEqual(obs, direct[obs.frame])
            else:
                self.assertEqual(obs.source, "layout_union")
        return track

    def test_single_leading_row_cannot_bring_second_row_forward(self):
        self.assert_preserved(staged_reveal())

    def test_independent_late_row_and_unrelated_keyframes_survive(self):
        tracks = staged_reveal()
        tracks[1].last_frame = 17
        tracks[1].observations.extend(ocr.BBoxObservation(f, BOTTOM, .95) for f in range(16, 18))
        unrelated = segment("other", C, 8, 22, ocr.PixelBBox(350, 220, 90, 35), shot=1, dx=2)
        unrelated.tracking = "keyframed"
        unrelated.bbox_keyframes = [
            ocr.BBoxKeyframe(o.frame, o.bbox, o.bbox, o.confidence)
            for o in (unrelated.observations[0], unrelated.observations[-1])
        ]
        self.assert_preserved([*tracks, unrelated])

    def test_trailing_single_child_does_not_extend_parent(self):
        self.assert_preserved([
            segment("parent", PARENT, 0, 1, FULL),
            segment("a", A, 2, 6, TOP),
            segment("b", B, 2, 4, BOTTOM),
        ])

    def test_three_rows_require_the_middle_row_too(self):
        self.assert_preserved([
            segment("parent", "\n".join((A, C, B)), 0, 1, ocr.PixelBBox(120, 70, 260, 110)),
            segment("a", A, 2, 5, TOP),
            segment("c", C, 2, 3, BOTTOM),
            segment("b", B, 2, 5, ocr.PixelBBox(140, 144, 210, 28)),
        ])

    def test_missing_frame_between_witnesses_is_not_filled(self):
        tracks = alternating()
        tracks[1:3] = [
            segment("a", A, 2, 2, TOP), segment("b", B, 4, 4, BOTTOM),
        ]
        original = deepcopy(tracks)
        result = run_layout(tracks)
        self.assertEqual(active_rows(result, 3), Counter())
        self.assertEqual({t.id: t for t in result}, {t.id: t for t in original})

    def test_unobserved_interior_or_padded_edges_are_not_evidence(self):
        for frames in ((2, 4), (3, 4), (2, 3), ()):
            with self.subTest(frames=frames):
                self.assert_preserved(alternating(child_frames=frames))

    def test_simultaneous_same_text_tracks_are_not_discarded(self):
        self.assert_preserved([
            *alternating(), segment("speaker", A, 2, 4, ocr.PixelBBox(170, 71, 230, 28)),
        ])

    def test_parent_does_not_authorize_deleting_overlapping_child(self):
        self.assert_preserved([*alternating(), segment("speaker", A, 0, 1, TOP)])

    def test_partial_text_and_invalid_geometry_do_not_establish_a_row(self):
        for text, bbox in ((A[:-1], TOP), (A, ocr.PixelBBox(130, 72, 230, 0)),
                           (A, BOTTOM)):
            with self.subTest(text=text, bbox=bbox):
                tracks = alternating()
                tracks[1] = segment("a", text, 2, 4, bbox)
                self.assert_preserved(tracks)

    def test_reuse_without_same_track_seed_and_projected_rows_are_not_proof(self):
        for source in ("reuse", "layout_union", "fragment_projection"):
            with self.subTest(source=source):
                tracks = alternating()
                tracks[1] = segment("a", A, 2, 4, TOP, source=source)
                self.assert_preserved(tracks)

    def test_bracketed_name_role_stays_as_supplied(self):
        role = "(\u5973\u4e3b)"
        self.assert_preserved([
            segment("label", A + "\n" + role, 0, 1, FULL),
            segment("name", A, 2, 4, TOP), segment("role", role, 2, 3, BOTTOM),
        ])

    def test_parent_dual_child_parent_reconstruction(self):
        self.assert_joined(alternating(), 7)

    def test_complete_child_span_next_to_parent_can_be_used(self):
        self.assert_joined(alternating()[:-1], 4)

    def test_moving_layout_and_established_reuse(self):
        track = self.assert_joined(alternating(dx=7, reuse=True), 7)
        xs = [obs.bbox.x for obs in track.observations]
        self.assertEqual(xs, sorted(set(xs)))
        self.assertEqual([obs.source for obs in track.observations],
                         ["ocr", "reuse", "layout_union", "layout_union", "layout_union",
                          "ocr", "reuse", "reuse"])

    def test_legacy_mode_still_projects_single_row(self):
        result = run_layout(staged_reveal(), preserve_membership=False)
        self.assertEqual([(t.text, t.first_frame, t.last_frame) for t in result],
                         [(PARENT, 10, 19)])
        self.assertEqual(result[0].observations[0].source, "layout_union")


if __name__ == "__main__":
    unittest.main()
