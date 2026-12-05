"""TASK-001 native track and reading ownership regressions."""

from dataclasses import replace
import unittest

from test_ocr_task001_track_protection import obs, track
import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


TEXT = "\u4e2d\u5c71\u4eba\u6c11"
VARIANT = TEXT + "\u5927"


def sign(name, text, x, *, anchor_x=None, motion=False, source="ocr", count=8, width=40):
    cover = (x if anchor_x is None else anchor_x, 90, 40, 160)
    return track(name, text, 0, 7, cover, [
        replace(obs(frame, (x + (frame if motion else 0), 90 + (frame if motion else 0), width, 160)),
                source=source)
        for frame in range(8)
    ], count=count)


class SuppressionTests(unittest.TestCase):
    def assert_tracks(self, pair, ids, *, preserve=True):
        result = ocr.suppress_duplicate_segments(pair, preserve_membership=preserve)
        self.assertEqual({d.id for d in result}, set(ids))
        for d in result:
            self.assertIs(d, next(item for item in pair if item.id == d.id))

    def test_adjacent_prefix_and_identical_text_with_either_keeper(self):
        for text in (TEXT, VARIANT):
            for moving in (False, True):
                for count in (7, 8, 9):
                    with self.subTest(text=text, moving=moving, count=count):
                        pair = [sign("a", TEXT, 70, motion=moving), sign("b", text, 99, motion=moving, count=count)]
                        self.assert_tracks(pair, ["a", "b"])
                        self.assert_tracks(pair[::-1], ["a", "b"])
                        self.assertEqual(len(ocr.suppress_duplicate_segments(pair)), 1)

    def test_coincident_jitter_and_partial_clip_still_deduplicate(self):
        for x, width in ((70, 40), (73, 40), (98, 12)):
            with self.subTest(x=x, width=width):
                self.assert_tracks([sign("a", TEXT, 70), sign("b", TEXT, x, anchor_x=70, width=width)], ["a"])

    def test_no_vote_from_derived_reuse_conflicting_or_one_shared_frame(self):
        a = sign("a", TEXT, 70)
        for source in ("reuse", "edge_projected", "ocr"):
            b = sign("b", TEXT, 99, source=source)
            if source == "ocr":
                b.observations = b.observations[:1]
            self.assert_tracks([a, b], ["a"])
        b = sign("b", TEXT, 99)
        b.observations.append(obs(3, (70, 90, 40, 160)))
        self.assert_tracks([a, b], ["a"])


if __name__ == "__main__":
    unittest.main()
