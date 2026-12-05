"""Synthetic controls for the separately replayed private real-evidence cases."""

from copy import deepcopy
import unittest

from test_ocr_task001_track_protection import obs, track
import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


META = ocr.VideoMetadata("synthetic.mp4", 640, 480, 30, 32, 32 / 30)
LEFT, RIGHT = "\u7532\u4e59\u4e19", "\u4e01\u620a\u5df1"


def sparse_seed_tracks():
    boxes = [(150, 270, 60, 23), (233, 269, 60, 23)]
    parts = [
        track(label, text, 2, 24, box, [
            obs(f, box) for f in range(2, 25) if f not in (7, 8, 9)
        ])
        for label, text, box in zip(("left", "right"), (LEFT, RIGHT), boxes, strict=True)
    ]
    bounds = (147, 265, 151, 33)
    seed = track("seed", LEFT + RIGHT, 7, 9, bounds, [
        obs(f, bounds, source="ocr" if f == 7 else "reuse") for f in range(7, 10)
    ])
    parts[1].observations.extend(obs(f, boxes[1], source="ocr_recovery") for f in (7, 8, 9))
    return [*parts, seed]


def reveal(rows):
    return ocr.coalesce_revealed_caption_fragments(rows, metadata=META, cover_padding_px=8)


def reading(text, x, y, width, height):
    return ocr.Detection(text, ocr.PixelBBox(x, y, width, height), .98, 0, 0, polygon=(
        (x, y), (x + width, y), (x + width, y + height), (x, y + height),
    ))


def group(rows, canonical=True):
    return ocr.group_nearby_multiline_blocks(
        rows, frame_width=META.width, frame_height=META.height, block_vertical_gap_factor=1.35,
        min_horizontal_overlap=.18, max_block_width_ratio=.72, canonical_captions=canonical,
    )


class RealTrackProtectionTests(unittest.TestCase):
    def test_bracketing_native_tracks_veto_absorption_but_cannot_delete_seed(self):
        originals = sparse_seed_tracks()
        output = {r.id: r for r in reveal(deepcopy(originals))}
        self.assertEqual(set(output), {"left", "right", "seed"})
        for item in originals:
            row = output[item.id]
            self.assertEqual((row.first_frame, row.last_frame, row.observations),
                             (item.first_frame, item.last_frame, item.observations))

    def test_single_fragment_without_independent_pair_can_reveal(self):
        _, right, seed = sparse_seed_tracks()
        merged, = reveal([right, seed])
        self.assertEqual((merged.text, merged.first_frame, merged.last_frame), (LEFT + RIGHT, 2, 24))

    def test_small_scale_vertical_column_and_horizontal_row_stay_independent(self):
        sign = reading(LEFT + RIGHT[:2], 225, 90, 13, 55)
        talk = reading(RIGHT + LEFT[:2], 150, 158, 178, 36)
        self.assertEqual(group([sign, talk]), [sign, talk])
        self.assertEqual(len(group([sign, talk], canonical=False)), 1)

    def test_two_horizontal_rows_and_malformed_quad_keep_existing_behavior(self):
        first = reading(LEFT + RIGHT[:2], 120, 88, 150, 31)
        second = reading(RIGHT + LEFT[:2], 122, 127, 149, 31)
        self.assertEqual(len(group([first, second])), 1)
        bad = ocr.Detection(first.text, first.bbox, first.confidence, 0, 0,
                            polygon=((0, 0), (3, 3), (0, 3), (3, 0)))
        self.assertFalse(ocr._incompatible_multiline_writing_axes(bad, second))


if __name__ == "__main__":
    unittest.main()
