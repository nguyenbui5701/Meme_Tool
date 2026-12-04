"""Offline B2a witnesses on accepted B1; these are not candidate acceptance tests."""

import unittest

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


UPPER = "\u5c71\u524d\u6628\u591c\u8d77\u98ce\uff0c\u6cb3\u8fb9\u4eca\u6668\u4e0b\u96e8"
LOWER = "\u8c01\u8fd8\u8981\u51fa\u95e8\u770b\u96e8\u5462\uff1f\uff1f\uff1f"
OPTS = dict(block_vertical_gap_factor=1.35, min_horizontal_overlap=.18,
            frame_width=1440, frame_height=1080, max_block_width_ratio=.72,
            canonical_captions=True)


def preblock(frame):
    if frame == 1546:
        specs = [
            ((151, 867, 234, 143), .9556977152824402,
             ((151, 956), (362, 867), (385, 921), (175, 1010))),
            ((273, 34, 896, 68), .9878475666046143,
             ((273, 37), (1169, 34), (1169, 99), (273, 102))),
            ((350, 161, 812, 78), .9927969574928284,
             ((350, 161), (1162, 164), (1162, 239), (350, 236))),
            ((478, 975, 100, 103), .9996844530105591,
             ((478, 979), (574, 975), (578, 1074), (482, 1078))),
        ]
    elif frame == 1548:
        specs = [
            ((150, 872, 233, 138), .9701921939849854,
             ((150, 956), (361, 872), (383, 926), (172, 1010))),
            ((273, 34, 896, 68), .9871445298194885,
             ((273, 37), (1169, 34), (1169, 99), (273, 102))),
            ((345, 149, 825, 100), .9942176938056946,
             ((345, 149), (1170, 149), (1170, 249), (345, 249))),
            ((489, 981, 101, 98), .9998619556427002,
             ((489, 981), (590, 981), (590, 1079), (489, 1079))),
        ]
    else:
        raise ValueError("No pre-block witness for this frame")
    texts = ("\u300a\u98ce\u5e73\u96e8\u9759\u300b", UPPER, LOWER, "\u4f60")
    return [ocr.Detection(text, ocr.PixelBBox(*box), score, frame, 1, "ocr", quad)
            for text, (box, score, quad) in zip(texts, specs)]


class B2GroupingWitnessTests(unittest.TestCase):
    def test_f1546_separate_control(self):
        lines = preblock(1546)
        self.assertEqual(ocr.group_nearby_multiline_blocks(lines, **OPTS),
                         [lines[1], lines[2], lines[0], lines[3]])

    def test_f1548_baseline_mixes_independent_rows(self):
        lines = preblock(1548)
        mixed, *other = ocr.group_nearby_multiline_blocks(lines, **OPTS)
        self.assertEqual(mixed.text, UPPER + "\n" + LOWER)
        self.assertEqual(mixed.bbox, ocr.PixelBBox(273, 34, 897, 215))
        self.assertEqual(other, [lines[0], lines[3]])

    def test_different_layer_ownership_has_identical_grouping_inputs(self):
        # In one scene the rows belong to different overlays. In the other
        # scene they belong to a single caption with an intentional line break.
        # Neither pixels nor layer membership are part of the grouping input.
        independent_scene = preblock(1548)
        multiline_scene = preblock(1548)
        independently_expected = [UPPER, LOWER]
        multiline_expected = [UPPER + "\n" + LOWER]
        self.assertEqual(independent_scene, multiline_scene)
        self.assertNotEqual(independently_expected, multiline_expected)
        outputs = [[d.text for d in ocr.group_nearby_multiline_blocks(scene, **OPTS)
                    if d.text.startswith((UPPER, LOWER))]
                   for scene in (independent_scene, multiline_scene)]
        self.assertEqual(outputs, [multiline_expected, multiline_expected])


if __name__ == "__main__":
    unittest.main()
