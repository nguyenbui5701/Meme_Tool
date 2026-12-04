"""Offline stage regressions. Missing Phase A observations are not real evidence."""

from copy import deepcopy
from dataclasses import replace
import unittest

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


M7 = ocr.VideoMetadata("fixture-m7.mp4", 1920, 1080, 30, 2785, 2785 / 30)
M10 = ocr.VideoMetadata("fixture-m10.mp4", 1440, 1080, 30, 4036, 4036 / 30)
LEFT = "\u6c5f\u5bcc\u8d35"
RIGHT = "\u6c5f\u4e8c\u72d7"
NOTE = "*\u88ab\u5acc\u5f03"
MARK = "\u4e8c\u80d6\u732b\u8036"
MID = "\u6ee1\u95e8\u602a\u5496"


def obs(frame, box, confidence=.98, source="ocr"):
    return ocr.BBoxObservation(frame, ocr.PixelBBox(*box), confidence, source)


def track(name, text, first, last, box, observations, *, shot=1, average=.98, count=None):
    box = ocr.PixelBBox(*box)
    count = len(observations) if count is None else count
    return ocr.SegmentDraft(
        name, text, shot, first, last, box, box, average * count, count,
        observed_bboxes=[item.bbox for item in observations], observations=observations,
    )


def l1_fixture(*, left=LEFT, right=RIGHT, remainder="", supplement=True):
    # Archive stage244/265 metadata and f1049-1051 native witnesses. The six
    # child and three seed samples at f984-986 are synthetic; that interval's
    # raw observations were not retained. Seed OCR/reuse counts match metadata.
    boxes = [(613, 837, 174, 62), (848, 831, 173, 65)]
    witnesses = [
        (1049, boxes[0], .997002124786377),
        (1050, boxes[0], .997002124786377),
        (1051, (613, 837, 173, 62), .9971718788146973),
    ], [
        (1049, boxes[1], .9992946982383728),
        (1050, boxes[1], .9992919564247131),
        (1051, boxes[1], .9992921948432922),
    ]
    children = []
    for index, (name, text, count, average) in enumerate((
        ("ocr_016", left, 185, .9968994456368524), ("ocr_015", right, 221, .9666496356148525),
    )):
        samples = [obs(*item) for item in witnesses[index]]
        if supplement:
            samples[:0] = [obs(frame, boxes[index]) for frame in range(984, 987)]
        children.append(track(name, text, 971, 1196, boxes[index], samples, count=count, average=average))
    box = (606, 827, 421, 77)
    seed = track("ocr_025", left + remainder + right, 984, 986, box,
                 [obs(f, box, .9979957938194275, "ocr" if f == 984 else "reuse")
                  for f in range(984, 987)] if supplement else [],
                 count=3, average=.9979957938194275)
    return [*children, seed]


def reveal(tracks):
    return ocr.coalesce_revealed_caption_fragments(tracks, metadata=M7, cover_padding_px=8)


def edge(tracks, metadata):
    return ocr.coalesce_edge_clipped_motion_fragments(
        tracks, metadata=metadata, sample_step_frames=1, cover_padding_px=8, max_gap_frames=12,
    )


def final(tracks, metadata=M7):
    rows = ocr.coalesce_canonical_caption_layouts(
        deepcopy(tracks), metadata=metadata, cover_padding_px=8, preserve_membership=True,
    )
    rows = ocr.resolve_temporal_segment_conflicts(rows, max_gap_frames=12, preserve_membership=True)
    rows = edge(rows, metadata)
    ocr.finalize_motion_tracking(rows, metadata=metadata, cover_padding_px=8)
    original_ids = [row.id for row in sorted(rows, key=lambda r: (r.first_frame, r.cover_bbox.y, r.cover_bbox.x))]
    return dict(zip(original_ids, [ocr.serialize_ocr_timeline_segment(row, metadata)
                                  for row in ocr.renumber_segments(rows)], strict=True))


class TrackProtectionTests(unittest.TestCase):
    def test_l1_parallel_names_survive_reveal_and_serialization(self):
        before = l1_fixture()
        result = reveal(deepcopy(before))
        self.assertEqual({r.id for r in result}, {"ocr_015", "ocr_016"})
        expected = {r.id: r for r in before[:2]}
        for row in result:
            original = expected[row.id]
            self.assertEqual((row.text, row.first_frame, row.last_frame, row.shot_index),
                             (original.text, 971, 1196, 1))
            self.assertEqual(row.observations, original.observations)
        timeline = final(result)
        self.assertEqual(timeline, final(before[:2]))
        self.assertEqual(len({item["id"] for item in timeline.values()}), 2)
        self.assertEqual({item["text"] for item in timeline.values()}, {LEFT, RIGHT})

    def test_same_prefix_and_same_text_keep_separate_geometry(self):
        for right in ("\u6c5f\u5bcc\u8363", LEFT):
            with self.subTest(right=right):
                result = reveal(l1_fixture(right=right))
                self.assertEqual({r.id for r in result}, {"ocr_015", "ocr_016"})
                left_row, right_row = sorted(result, key=lambda r: r.anchor_bbox.x)
                self.assertEqual([left_row.text, right_row.text], [LEFT, right])
                self.assertLess(left_row.anchor_bbox.x + left_row.anchor_bbox.width,
                                right_row.anchor_bbox.x)
                self.assertEqual(len(final(result)), 2)

    def test_native_remainder_or_unverified_coverage_is_not_deleted(self):
        for remainder, incomplete in (("\u4e2d", False), ("", True)):
            with self.subTest(remainder=remainder, incomplete=incomplete):
                inputs = l1_fixture(remainder=remainder)
                if incomplete:
                    inputs[0].observations = [o for o in inputs[0].observations if o.frame != 984]
                result = {r.id: r for r in reveal(deepcopy(inputs))}
                self.assertEqual(set(result), {r.id for r in inputs})
                for row in inputs:
                    self.assertEqual(result[row.id].observations, row.observations)
                    self.assertEqual((result[row.id].first_frame, result[row.id].last_frame),
                                     (row.first_frame, row.last_frame))

    def test_sparse_archive_already_keeps_both_names_and_seed(self):
        fixture = l1_fixture(supplement=False)
        self.assertEqual(final(reveal(deepcopy(fixture))), final(fixture))

    def test_seed_reuse_without_native_lineage_cannot_license_deletion(self):
        rows = l1_fixture()
        seed = rows[-1]
        seed.observations[0] = replace(seed.observations[0], source="layout_union")
        result = {row.id for row in reveal(rows)}
        self.assertEqual(result, {"ocr_016", "ocr_015", "ocr_025"})

    def test_out_of_scope_same_text_competitor_does_not_supply_coverage(self):
        rows = l1_fixture()
        rows[0].observations = [o for o in rows[0].observations if o.frame != 984]
        competitor = deepcopy(rows[0])
        competitor.id = "elsewhere"
        competitor.shot_index = 2
        competitor.observations.insert(0, obs(984, (613, 837, 174, 62)))
        self.assertEqual({r.id for r in reveal([*rows, competitor])},
                         {"ocr_016", "ocr_015", "ocr_025", "elsewhere"})

    def test_conflicting_in_scope_ownership_cannot_license_deletion(self):
        rows = l1_fixture()
        competitor = deepcopy(rows[0])
        competitor.id = "other"
        competitor.observations = [
            replace(o, bbox=replace(o.bbox, x=o.bbox.x + 16)) for o in competitor.observations
        ]
        self.assertEqual({r.id for r in reveal([*rows, competitor])},
                         {"ocr_016", "ocr_015", "ocr_025", "other"})

    def test_derived_or_reuse_cannot_establish_two_identities(self):
        for source in ("reuse", "fragment_projection", "layout_union"):
            with self.subTest(source=source):
                tracks = l1_fixture()
                tracks[1].observations = [ocr.BBoxObservation(o.frame, o.bbox, o.confidence, source)
                                          for o in tracks[1].observations]
                result = reveal(tracks)
                self.assertEqual([r.id for r in result], ["ocr_025"])
                self.assertTrue(any(o.source == "fragment_projection" for o in result[0].observations))

    def test_genuine_prefix_and_suffix_still_recover_and_gap_or_shot_do_not_join(self):
        for part in (0, 1):
            with self.subTest(part=part):
                inputs = l1_fixture()
                self.assertEqual([r.id for r in reveal([inputs[part], inputs[2]])], ["ocr_025"])
                inputs = l1_fixture()
                inputs[part].shot_index = 2
                self.assertEqual(len(reveal([inputs[part], inputs[2]])), 2)
                inputs = l1_fixture()
                inputs[part].last_frame = 982
                self.assertEqual(len(reveal([inputs[part], inputs[2]])), 2)

    def test_l4_layout_and_edge_keep_note_and_watermark_separate(self):
        # Minimized stage203/227 reconstruction. The watermark at f1320 was
        # visible in the raw trace but not retained as a stage227 observation.
        note = track("ocr_018", NOTE, 1256, 1424, (115, 643, 230, 76), [
            obs(1256, (150, 650, 159, 60), .9670889973640442),
            obs(1320, (116, 643, 229, 76), .9676072597503662),
            obs(1408, (115, 642, 233, 79), .9824786186218262),
        ], shot=0, count=166, average=.9736423503203564)
        mark = track("ocr_023", MARK, 1266, 1408, (54, 436, 218, 57), [
            obs(1266, (63, 330, 168, 59), .992651104927063),
            obs(1319, (56, 399, 218, 58), .9916719198226929, "reuse"),
            obs(1340, (55, 428, 218, 54), .9935131072998047, "reuse"),
            obs(1408, (51, 514, 222, 64), .9933555722236633),
        ], shot=0, count=125, average=.9810217208862305)
        seed = track("ocr_037", MARK + MARK[-1] + "\n" + MID + "\n" + NOTE,
                     1412, 1412, (48, 512, 301, 209), [], shot=0, count=1, average=.9338798920313517)
        seed.source = "archive_unknown"
        inputs = [note, mark, seed]
        layouts = ocr.coalesce_canonical_caption_layouts(
            deepcopy(inputs), metadata=M10, cover_padding_px=8, preserve_membership=True,
        )
        self.assertEqual({r.id: (r.first_frame, r.last_frame) for r in layouts},
                         {r.id: (r.first_frame, r.last_frame) for r in inputs})
        edge_output = {r.id: r for r in edge(deepcopy(layouts), M10)}
        self.assertEqual(set(edge_output), {r.id for r in inputs})
        self.assertEqual(edge_output[note.id].observations, note.observations)
        self.assertEqual(edge_output[mark.id].observations, mark.observations)
        timeline = final(inputs, M10)
        active = {key for key, item in timeline.items()
                  if item["first_visible_frame"] <= 1320 <= item["last_visible_frame"]}
        self.assertEqual(active, {note.id, mark.id})
        self.assertEqual(timeline[note.id]["last_visible_frame"], 1424)
        self.assertEqual(timeline[mark.id]["last_visible_frame"], 1408)
        self.assertEqual(timeline[seed.id]["first_visible_frame"], 1412)

    def test_moving_edge_recovery_keeps_keyframes_with_same_row_count(self):
        for rows in (1, 2):
            with self.subTest(rows=rows):
                text = LEFT + RIGHT
                part = RIGHT
                if rows == 2:
                    text += "\n" + MID + RIGHT
                    part += "\n" + RIGHT
                height = 32 * rows
                full = track("full", text, 12, 17, (14, 90, 150, height), [
                    obs(f, (14 + (f - 12) * 14, 90, 150, height)) for f in range(12, 18)
                ])
                fragment = track("part", part, 9, 11, (0, 90, 75, height), [
                    obs(f, (0, 90, 75 + (f - 9) * 14, height)) for f in range(9, 12)
                ])
                controls = final([fragment, full])
                self.assertEqual(set(controls), {"full"})
                item = controls["full"]
                self.assertEqual((item["text"], item["first_visible_frame"], item["last_visible_frame"]),
                                 (text, 9, 17))
                self.assertEqual(item["bbox_keyframes"][0]["frame"], 9)
                self.assertEqual(item["bbox_keyframes"][-1]["frame"], 17)

    def test_both_archived_edge_routes_cannot_consume_native_interior_note(self):
        # Unwatched seed samples are not fabricated as OCR. The alternate
        # route's projection samples come from the prior trial's stage trace.
        for name, text, start, end, box, samples in (
            ("ocr_037", MARK + MARK[-1] + "\n" + MID + "\n" + NOTE,
             1412, 1412, (48, 512, 301, 209), []),
            ("ocr_053", "\u300a\u6ee1" + NOTE[1:],
             1430, 1447, (27, 606, 332, 134),
             [obs(f, (27, 614, 332, 134), .86, "fragment_projection") for f in range(1430, 1444)]
             + [obs(f, (27, 606, 332, 134), .9, "archive_unknown") for f in (1444, 1447)]),
        ):
            with self.subTest(route=name):
                note_box = (116, 643, 229, 76)
                note = track("ocr_018", NOTE, 1256, 1424, note_box, [
                    obs(1256, (150, 650, 159, 60)),
                    obs(1320, note_box, .9676072597503662),
                    obs(1408, (115, 642, 233, 79)),
                ], shot=0, count=166)
                seed = track(name, text, start, end, box, samples, shot=0, count=1)
                seed.source = "archive_unknown"
                result = {r.id: r for r in edge(deepcopy([seed, note]), M10)}
                self.assertEqual(set(result), {seed.id, note.id})
                self.assertEqual(result[note.id].observations, note.observations)
                self.assertEqual((result[note.id].first_frame, result[note.id].last_frame), (1256, 1424))

    def test_derived_or_unknown_boundary_cannot_replace_fragment_witness(self):
        full = track("full", LEFT + RIGHT, 12, 15, (14, 90, 150, 32), [
            obs(f, (14 + (f - 12) * 14, 90, 150, 32)) for f in range(12, 16)
        ])
        for source in ("fragment_projection", "archive_unknown", "reuse"):
            with self.subTest(source=source):
                fragment = track("part", RIGHT, 9, 11, (0, 90, 75, 32), [
                    obs(f, (0, 90, 75, 32), source=source) for f in range(9, 12)
                ])
                self.assertEqual({r.id for r in edge(deepcopy([fragment, full]), M7)}, {"part", "full"})

    def test_native_boundary_witness_from_wrong_transition_not_used(self):
        full = track("full", LEFT + RIGHT, 12, 15, (80, 90, 150, 32), [
            obs(f, (80 + (f - 12) * 14, 90, 150, 32)) for f in range(12, 16)
        ])
        part = track("part", RIGHT, 3, 11, (0, 90, 75, 32), [
            obs(f, (8 * (f - 3), 90, 75 + (f - 3) * 4, 32)) for f in range(3, 12)
        ])
        self.assertEqual({r.id for r in edge(deepcopy([part, full]), M7)}, {"part", "full"})

    def test_right_boundary_prefix_cannot_enter_from_wrong_edge(self):
        full = track("full", LEFT + RIGHT, 12, 15, (14, 90, 150, 32), [
            obs(f, (14 + (f - 12) * 14, 90, 150, 32)) for f in range(12, 16)
        ])
        part = track("part", LEFT, 9, 11, (M7.width - 75, 90, 75, 32), [
            obs(f, (M7.width - 75, 90, 75, 32)) for f in range(9, 12)
        ])
        self.assertEqual({r.id for r in edge(deepcopy([part, full]), M7)}, {"part", "full"})

    def test_separate_same_text_speakers_do_not_share_a_boundary_witness(self):
        full = track("full", LEFT, 10, 14, (0, 90, 150, 32), [
            obs(f, (0, 90, 150, 32)) for f in range(10, 15)
        ])
        other = track("other", LEFT, 9, 15, (500, 90, 150, 32), [
            obs(f, (500, 90, 150, 32)) for f in range(9, 16)
        ], average=.96)
        self.assertEqual({r.id for r in edge(deepcopy([other, full]), M7)}, {"other", "full"})

    def test_successful_first_recovery_cannot_launder_edge_evidence(self):
        full = track("full", LEFT + RIGHT, 12, 17, (14, 90, 150, 32), [
            obs(f, (14 + (f - 12) * 14, 90, 150, 32)) for f in range(12, 18)
        ])
        clipped = track("clipped", RIGHT, 9, 11, (0, 90, 75, 32), [
            obs(f, (0, 90, 75 + (f - 9) * 14, 32)) for f in range(9, 12)
        ])
        recovered, = edge([clipped, full], M7)
        self.assertTrue(any(o.source == "fragment_projection"
                            and ocr.bbox_is_horizontally_clipped(o.bbox, M7)
                            for o in recovered.observations))
        interior = track("interior", RIGHT, 3, 8, (30, 90, 75, 32), [
            obs(f, (30, 90, 75, 32)) for f in range(3, 9)
        ])
        result = {r.id: r for r in edge(deepcopy([interior, recovered]), M7)}
        self.assertEqual(set(result), {"interior", "full"})
        self.assertEqual(result["interior"].observations, interior.observations)
        self.assertEqual(result["full"].first_frame, 9)


if __name__ == "__main__":
    unittest.main()
