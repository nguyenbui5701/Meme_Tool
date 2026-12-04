import math
import unittest
from dataclasses import replace

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


OPTS = dict(block_vertical_gap_factor=1.35, min_horizontal_overlap=.18,
            frame_width=1920, frame_height=1080, max_block_width_ratio=.72,
            canonical_captions=True)
UPPER = "\u4e00\u4e8c\u4e09\u56db\u4e94"
LOWER = "\u516d\u4e03"


def detection(text, polygon, confidence=.99):
    xs, ys = zip(*polygon)
    x, y = math.floor(min(xs)), math.floor(min(ys))
    box = ocr.PixelBBox(x, y, math.ceil(max(xs))-x, math.ceil(max(ys))-y)
    return ocr.Detection(text, box, confidence, 1707, 1, "ocr", polygon=polygon)


def rectangle(text, x, y, w, h, angle=0):
    # Rotate in a common coordinate system so the inter-row geometry rotates too.
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    polygon = tuple((u*c-v*s, u*s+v*c) for u, v in
                    ((x, y), (x+w, y), (x+w, y+h), (x, y+h)))
    return detection(text, polygon)


def l2():
    # Exact authorized geometry; synthetic glyphs preserve the respective counts.
    return (detection(UPPER, ((1253, 243), (1712, 256), (1709, 352), (1250, 340)), .925127),
            detection(LOWER, ((1522, 391), (1598, 391), (1598, 537), (1522, 537)), .997706))


class LayerMembershipTests(unittest.TestCase):
    def assert_separate(self, upper, lower):
        self.assertFalse(ocr.belongs_to_multiline_block(lower, [upper], **OPTS))
        self.assertEqual(ocr.group_nearby_multiline_blocks([upper, lower], **OPTS), [upper, lower])

    def assert_joined(self, upper, lower, **opts):
        self.assertTrue(ocr.belongs_to_multiline_block(lower, [upper], **opts))
        expected = upper.text + "\n" + lower.text
        self.assertEqual([d.text for d in ocr.group_nearby_multiline_blocks([upper, lower], **opts)], [expected])

    def test_l2_horizontal_dialogue_and_vertical_sign_are_separate(self):
        upper, lower = l2()
        self.assertEqual(upper.bbox, ocr.PixelBBox(1250, 243, 462, 109))
        self.assertEqual(lower.bbox, ocr.PixelBBox(1522, 391, 76, 146))
        # Both top-edge angles are almost horizontal; that is not the writing axis.
        self.assertIsNone(ocr.oriented_multiline_continuation(upper, lower, frame_height=1080))
        self.assert_separate(upper, lower)

    def test_vertical_sign_does_not_attach_transitively(self):
        upper, sign = l2()
        first = rectangle(UPPER, 1250, 155, 462, 85)
        joined = ocr.group_nearby_multiline_blocks([sign, upper, first], **OPTS)
        self.assertEqual([d.text for d in joined], [first.text + "\n" + upper.text, sign.text])
        self.assertEqual(joined[1], sign)

    def test_upright_and_rotated_multiline(self):
        for angle in (0, 12):
            with self.subTest(angle=angle):
                self.assert_joined(rectangle(UPPER, 500, 245, 420, 87, angle),
                                   rectangle(UPPER, 530, 337, 360, 87, angle), **OPTS)

    def test_centered_short_tail(self):
        self.assert_joined(rectangle(UPPER, 1250, 243, 462, 105),
                           rectangle(LOWER, 1465, 355, 190, 105), **OPTS)

    def test_tight_name_role(self):
        self.assert_joined(rectangle(LOWER, 650, 680, 144, 70),
                           rectangle("(\u914d\u89d2)", 647, 749, 150, 64), **OPTS)

    def test_top_boundary_continuation(self):
        self.assert_joined(rectangle(UPPER, 575, 119, 350, 58),
                           rectangle(UPPER, 575, 180, 350, 58), **OPTS)

    def test_independent_vertical_line_and_same_text_speakers_remain(self):
        upper, lower = l2()
        self.assertEqual(ocr.group_nearby_multiline_blocks([lower], **OPTS), [lower])
        other = rectangle(UPPER, 500, 243, 462, 109)
        self.assertEqual(ocr.group_nearby_multiline_blocks([other, upper], **OPTS), [other, upper])

    def test_unknown_polygons_preserve_existing_behavior(self):
        upper, lower = l2()
        for polygon in ((), ((0, 0), (0, 0), (0, 1), (0, 1)),
                        ((1522, 391), (1598, 537), (1598, 391), (1522, 537)),
                        ((math.nan, 391), (1598, 391), (1598, 537), (1522, 537))):
            with self.subTest(polygon=polygon):
                self.assert_joined(upper, replace(lower, polygon=polygon), **OPTS)

    def test_noncanonical_membership_unchanged(self):
        upper, lower = l2()
        self.assert_joined(upper, lower, **{**OPTS, "canonical_captions": False})
