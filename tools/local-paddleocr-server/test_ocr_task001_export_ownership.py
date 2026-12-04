"""Adversarial export checks using real OCR drafts, with no media or model."""

from copy import deepcopy
import unittest

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr
from task001_row_visibility import RowVisibility


META = ocr.VideoMetadata("ownership-fixture.mp4", 1000, 1000, 30, 30, 1)
UPPER = ocr.PixelBBox(10, 10, 100, 30)
LOWER = ocr.PixelBBox(10, 50, 100, 30)
UNION = ocr.PixelBBox(10, 10, 100, 70)
NEAR = ocr.PixelBBox(11, 10, 100, 30)
OTHER = ocr.PixelBBox(10, 50, 100, 30)


def visibility(step=1):
    return RowVisibility(metadata=META, sample_step=step, max_gap=4,
                         text_key=ocr.normalize_text, iou=ocr.bbox_iou, min_iou=.12)


def fresh(state, frame, *entries, shot=0):
    rows = tuple(ocr.Detection(text, box, .96, frame, shot) for text, box in entries)
    if len(rows) == 1:
        state.fresh(list(rows), [(rows[0], rows)], frame, shot)
    else:
        parent = ocr.merge_multiline_block(list(rows))
        state.fresh([parent], [(parent, rows)], frame, shot)
    return rows


def draft(text, box, first, last, *, shot=0, number=1, evidence=()):
    seed = ocr.Detection(text, box, .96, first, shot)
    result = ocr.new_segment_draft(seed, segment_index=number, cover_padding_px=0, metadata=META)
    result.last_frame = last
    ocr.replace_segment_observations(result, [
        ocr.BBoxObservation(row.frame, row.bbox, row.confidence, row.source) for row in evidence
    ])
    return result


def simultaneous():
    state = visibility()
    history = [fresh(state, f, ("X", UPPER))[0] for f in range(2)]
    a, b = fresh(state, 2, ("X", UPPER), ("X", LOWER))
    collapsed = [draft("X", UNION, 0, 2, evidence=[*history, a])]
    return state, collapsed, [draft("X", UPPER, 0, 2, evidence=[*history, a]),
                              draft("X", LOWER, 2, 2, number=2, evidence=[b])]


def cross_shot():
    state = visibility()
    history = [fresh(state, f, ("X", UPPER))[0] for f in range(2)]
    a, b = fresh(state, 2, ("X", UPPER), ("Y", LOWER))
    orphan, = fresh(state, 3, ("X", UPPER), shot=1)
    return state, [draft("X", UPPER, 0, 3, evidence=[*history, a]),
                   draft("Y", LOWER, 2, 2, number=2, evidence=[b])], orphan


def check(state, segments):
    state.validate(segments, ocr.segment_cover_bbox_at_frame)


class ExportOwnershipTests(unittest.TestCase):
    def test_single_union_export_cannot_consume_simultaneous_same_text_tokens(self):
        state, collapsed, _ = simultaneous()
        self.assertEqual(state.families, {frozenset((1, 2))})
        self.assertEqual([state.support[t][-1].frame for t in (1, 2)], [2, 2])
        with self.assertRaisesRegex(ValueError, "simultaneous"):
            check(state, collapsed)

    def test_fresh_same_text_token_after_cut_does_not_license_old_export(self):
        state, forged, _ = cross_shot()
        self.assertIsNone(state.support[3][0].predecessor)
        self.assertEqual([state.support[t][-1].row.shot_index for t in (1, 3)], [0, 1])
        with self.assertRaisesRegex(ValueError, "visibility support|lineage"):
            check(state, forged)

    def test_no_lineage_from_single_post_cut_read_even_if_copied_to_export(self):
        state, forged, orphan = cross_shot()
        forged[0].observations.append(ocr.BBoxObservation(3, orphan.bbox, orphan.confidence, orphan.source))
        with self.assertRaisesRegex(ValueError, "lineage"):
            check(state, forged)

    def test_same_shot_new_token_cannot_extend_lifetime_using_text_overlap(self):
        state = visibility()
        history = [fresh(state, f, ("X", UPPER))[0] for f in range(2)]
        a, b = fresh(state, 2, ("X", UPPER), ("Y", LOWER))
        next_rows = [fresh(state, f, ("X", OTHER))[0] for f in (3, 4)]
        self.assertEqual(state.support[3][0].predecessor, None)
        forged = [draft("X", UNION, 0, 4, evidence=[*history, a, *next_rows]),
                  draft("Y", LOWER, 2, 2, number=2, evidence=[b])]
        with self.assertRaisesRegex(ValueError, "lineage"):
            check(state, forged)

    def test_same_text_speakers_and_disjoint_split_exports_are_valid(self):
        state, _, separate = simultaneous()
        original = deepcopy(separate)
        check(state, separate)
        self.assertEqual(separate, original)
        a = separate[0]
        split = [
            draft("X", UPPER, 0, 1, evidence=[r.row for r in state.support[1][:2]]),
            draft("X", UPPER, 2, 2, number=3, evidence=[state.support[1][2].row]),
            separate[1],
        ]
        check(state, split)
        self.assertEqual(a.last_frame, 2)

    def test_ambiguous_export_is_not_resolved_by_nearest_geometry(self):
        state, _, separate = simultaneous()
        ambiguous = draft("X", ocr.PixelBBox(11, 11, 95, 30), 0, 2, number=3)
        with self.assertRaisesRegex(ValueError, "valid units"):
            check(state, [*separate, ambiguous])

    def test_missing_protected_row_is_not_ignored(self):
        state, _, separate = simultaneous()
        with self.assertRaisesRegex(ValueError, "0 valid units"):
            check(state, separate[:1])

    def test_genuine_gap_cannot_be_filled_by_two_explicit_observation_runs(self):
        state = visibility()
        earlier = [fresh(state, f, ("X", UPPER))[0] for f in range(2)]
        a, b = fresh(state, 2, ("X", UPPER), ("Y", LOWER))
        later = [fresh(state, f, ("X", NEAR))[0] for f in (8, 9)]
        separate = [draft("X", UPPER, 0, 2, evidence=[*earlier, a]),
                    draft("X", NEAR, 8, 9, number=2, evidence=later),
                    draft("Y", LOWER, 2, 2, number=3, evidence=[b])]
        check(state, separate)
        forged = [draft("X", UPPER, 0, 9, evidence=[*earlier, a, *later]), separate[-1]]
        with self.assertRaisesRegex(ValueError, "visibility support|lineage"):
            check(state, forged)

    def test_native_cross_shot_static_continuation_keeps_supported_overlap(self):
        # Like the m8 banner, the protected identity starts in the second shot.
        state = visibility()
        earlier = [fresh(state, f, ("X", UPPER))[0] for f in (0, 1)]
        later = [fresh(state, f, ("X", NEAR), shot=1)[0] for f in (2, 3)]
        a, b = fresh(state, 4, ("X", NEAR), ("Y", LOWER), shot=1)
        segments = [
            draft("X", UPPER, 0, 1, evidence=earlier),
            draft("X", NEAR, 2, 4, shot=1, number=2, evidence=[*later, a]),
            draft("Y", LOWER, 4, 4, shot=1, number=3, evidence=[b]),
        ]
        joined = ocr.coalesce_continuous_static_overlays_across_shots(segments, metadata=META,
                                                                     cover_padding_px=0)
        self.assertEqual([(s.text, s.first_frame, s.last_frame) for s in joined],
                         [("X", 0, 4), ("Y", 4, 4)])
        check(state, joined)

    def test_sparse_reuse_retains_sample_interval_without_becoming_fresh(self):
        state = visibility(step=2)
        a0, = fresh(state, 0, ("X", UPPER))
        a2, = fresh(state, 2, ("X", UPPER))
        clone = ocr.Detection(a2.text, a2.bbox, a2.confidence, 4, a2.shot_index, "reuse")
        state.reuse([clone], 4, 0)
        a6, b6 = fresh(state, 6, ("X", UPPER), ("Y", LOWER))
        self.assertEqual(state.support[1][2].provenance, "reuse")
        self.assertEqual(state.support[1][2].predecessor, 2)
        check(state, [draft("X", UPPER, 0, 7, evidence=[a0, a2, clone, a6]),
                      draft("Y", LOWER, 6, 7, number=2, evidence=[b6])])

    def test_coextensive_multiline_remains_outside_protected_export_guard(self):
        state = visibility()
        for frame in (0, 1, 2):
            fresh(state, frame, ("X", UPPER), ("Y", LOWER))
        self.assertFalse(state.families)
        check(state, [draft("X\nY", UNION, 0, 2)])


if __name__ == "__main__":
    unittest.main()
