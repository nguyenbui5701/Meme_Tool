"""TASK-001 native track and reading ownership regressions."""

from dataclasses import replace
import unittest

from test_ocr_task001_track_protection import obs, track
from test_ocr_task001_export_ownership import UPPER, LOWER, check, draft, fresh, visibility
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


def readings():
    state = visibility()
    a = [fresh(state, f, ("X", UPPER))[0] for f in range(2)]
    protected, peer = fresh(state, 2, ("X", UPPER), ("Y", LOWER))
    a.append(protected)
    a.extend(fresh(state, f, ("Z", UPPER))[0] for f in (3, 4))
    a.append(fresh(state, 5, ("X", UPPER))[0])
    return state, draft("Z", UPPER, 0, 5, evidence=a), draft("Y", LOWER, 2, 2, number=2, evidence=[peer])


class ReadingTests(unittest.TestCase):
    def test_same_shot_native_variant_and_recurrence_preserve_representative(self):
        state, a, b = readings()
        check(state, [a, b])
        self.assertEqual(a.text, "Z")
        self.assertEqual(len(a.observations), 6)

    def test_competing_exact_owner_is_rejected(self):
        state, a, b = readings()
        competing = draft("X", UPPER, 0, 2, number=3)
        with self.assertRaisesRegex(ValueError, "valid units"):
            check(state, [a, b, competing])

    def test_competing_lineage_owner_is_rejected(self):
        state, a, b = readings()
        competing = replace(a, id="another")
        with self.assertRaisesRegex(ValueError, "valid units"):
            check(state, [a, b, competing])

    def test_ambiguous_signature_and_nearby_alternate_native_peer(self):
        for ambiguous_signature in (True, False):
            with self.subTest(ambiguous_signature=ambiguous_signature):
                state, a, b = readings()
                sample = state.support[3][0]
                row = sample.row if ambiguous_signature else replace(sample.row, confidence=.91)
                state.support[4].append(replace(sample, token=4, row=row))
                with self.assertRaisesRegex(ValueError, "valid units"):
                    check(state, [a, b])

    def test_copied_unrelated_native_rows_do_not_establish_physical_lineage(self):
        state, a, b = readings()
        a.observations = [replace(obs, bbox=LOWER) if obs.frame in (3, 4) else obs for obs in a.observations]
        state.support[3] = [replace(s, row=replace(s.row, bbox=LOWER)) for s in state.support[3]]
        a.cover_bbox = ocr.PixelBBox(10, 10, 100, 70)
        with self.assertRaisesRegex(ValueError, "valid units"):
            check(state, [a, b])

    def test_alternate_chain_cannot_use_missing_derived_or_wrong_observations(self):
        for case in ("gap", "derived", "signature", "shot", "predecessor", "reuse"):
            with self.subTest(case=case):
                state, a, b = readings()
                if case == "gap":
                    a.observations.pop(3)
                elif case in {"derived", "reuse"}:
                    a.observations[3] = replace(a.observations[3], source="edge_projected" if case == "derived" else "reuse")
                elif case == "signature":
                    a.observations[3] = replace(a.observations[3], confidence=.95)
                else:
                    event = state.support[3][0]
                    state.support[3][0] = (replace(event, row=replace(event.row, shot_index=1)) if case == "shot"
                                           else replace(event, predecessor=2))
                with self.assertRaises(ValueError):
                    check(state, [a, b])


if __name__ == "__main__":
    unittest.main()
