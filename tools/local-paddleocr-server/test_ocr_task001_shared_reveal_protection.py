"""Independent native pairs must survive both reveal stages."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import video_ocr_timeline_v4_smooth_fix3_no_flicker as o
from test_ocr_task001_track_protection import LEFT, RIGHT, M7, obs, track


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


if __name__ == "__main__":
    unittest.main()
