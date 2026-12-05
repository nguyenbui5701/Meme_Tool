"""Independent native pairs must survive both reveal stages."""

from dataclasses import replace
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import video_ocr_timeline_v4_smooth_fix3_no_flicker as o
from test_ocr_task001_track_protection import LEFT, RIGHT, M7, l1_fixture, obs, track


def fixture():
    left = (130, 820, 175, 65)
    right = (365, 820, 175, 65)
    union = (120, 815, 425, 75)
    return [
        track("l", LEFT, 2, 7, left, [obs(f, left) for f in (2, 3, 5, 6, 7)]),
        track("r", RIGHT, 2, 8, right, [obs(f, right) for f in (2, 3, 5, 6, 7, 8)]),
        track("seed", LEFT + RIGHT, 4, 8, union, [obs(f, union) for f in (4, 6, 8)]),
    ]


class SharedRevealTests(unittest.TestCase):
    def pixel(self, rows, *, protection=None):
        detections = [o.Detection(r.text, x.bbox, x.confidence, x.frame, r.shot_index, x.source)
                      for r in rows for x in r.observations]
        cap = Mock()
        cap.isOpened.return_value = True
        with patch.object(o.cv2, "VideoCapture", return_value=cap), \
             patch.object(o, "verify_reveal_glyph_path", return_value=[]) as bridge:
            output = o.coalesce_pixel_verified_reveals(
                rows, detections=detections, video_path=Path("fixture"), metadata=M7,
                cover_padding_px=8, _protection=protection)
        return output, bridge

    def test_pixel_reveal_does_not_consume_a_proven_independent_prefix(self):
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                rows = fixture()
                expected = {r.id: (r.first_frame, r.last_frame, r.observations[:]) for r in rows}
                detections = [o.Detection(r.text, x.bbox, x.confidence, x.frame, r.shot_index, x.source)
                              for r in rows for x in r.observations]
                cap = Mock()
                cap.isOpened.return_value = True
                with patch.object(o.cv2, "VideoCapture", return_value=cap), \
                     patch.object(o, "verify_reveal_glyph_path", return_value=[]) as bridge:
                    output = o.coalesce_pixel_verified_reveals(
                        rows[::-1] if reverse else rows, detections=detections, video_path=Path("fixture"),
                        metadata=M7, cover_padding_px=8)
                bridge.assert_not_called()
                output = o.coalesce_revealed_caption_fragments(output, metadata=M7, cover_padding_px=8)
                self.assertEqual({r.id: (r.first_frame, r.last_frame, r.observations) for r in output}, expected)

    def test_frozen_witnesses_guard_alternate_target_and_projected_seed(self):
        rows = fixture()
        alternate = replace(deepcopy(rows[-1]), id="alternate", text=LEFT + RIGHT[:-1] + "\u6c5f")
        unprotected, bridge = self.pixel([deepcopy(rows[0]), deepcopy(alternate)])
        bridge.assert_called_once()
        self.assertEqual([r.id for r in unprotected], ["alternate"])
        for reverse in (False, True):
            candidates = deepcopy([*rows, alternate])
            frozen = o._reveal_protection(candidates)
            pixel, bridge = self.pixel(candidates[::-1] if reverse else candidates, protection=frozen)
            bridge.assert_not_called()
            original_seed = next(r for r in pixel if r.id == "seed")
            original_seed.observations = [replace(x, source="fragment_projection") for x in original_seed.observations]
            self.assertFalse(o._reveal_protection(pixel)[0].get(id(original_seed), (False, False))[0])
            out = o.coalesce_revealed_caption_fragments(
                pixel, metadata=M7, cover_padding_px=8, _protection=frozen)
            self.assertEqual({r.id for r in out}, {"seed", "l", "r", "alternate"})
            for part in rows[:2]:
                self.assertEqual(next(r for r in out if r.id == part.id).observations, part.observations)

    def test_no_witness_from_nonfresh_conflicting_or_cross_shot_child(self):
        for case in ("reuse", "conflicting", "shot", "location", "unrelated", "temporal"):
            with self.subTest(case=case):
                a, b, seed = fixture()
                if case == "shot":
                    b.shot_index += 1
                elif case == "reuse":
                    b.observations = [replace(x, source="reuse") for x in b.observations]
                elif case == "location":
                    b.observations = [replace(x, bbox=o.PixelBBox(800, 820, 175, 65)) for x in b.observations]
                elif case == "unrelated":
                    b.text = LEFT + "\u6c5f"
                elif case == "temporal":
                    b.first_frame, b.last_frame = 10, 12
                else:
                    b.observations += [replace(x, bbox=o.PixelBBox(800, 820, 175, 65))
                                       for x in b.observations]
                _, bridge = self.pixel([a, b, seed])
                bridge.assert_called_once()

    def test_redundancy_still_requires_full_native_seed_coverage(self):
        covered = l1_fixture()
        ambiguous = deepcopy(covered)
        ambiguous.append(replace(deepcopy(ambiguous[1]), id="competing"))
        for rows, expected in ((covered, {"ocr_015", "ocr_016"}),
                               (ambiguous, {"ocr_015", "ocr_016", "ocr_025", "competing"})):
            with self.subTest(expected=expected):
                frozen = o._reveal_protection(rows)
                actual = o.coalesce_revealed_caption_fragments(
                    rows, metadata=M7, cover_padding_px=8, _protection=frozen)
                self.assertEqual({r.id for r in actual}, expected)


if __name__ == "__main__":
    unittest.main()
