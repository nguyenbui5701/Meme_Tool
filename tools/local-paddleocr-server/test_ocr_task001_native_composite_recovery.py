"""One-call native composite recovery using controlled OCR responses."""

from dataclasses import replace
import unittest
from unittest.mock import Mock

import numpy as np

import video_ocr_timeline_v4_smooth_fix3_no_flicker as o

LEFT, RIGHT = "\u7532\u4e59\u4e19", "\u4e01\u620a\u5df1"


def row(text, x, w, frame, source="ocr"):
    y, h = 36, 24
    return o.Detection(text, o.PixelBBox(x, y, w, h), .98, frame, 0, source,
                       ((x, y), (x + w, y), (x + w, y + h), (x, y + h)))


def fixture():
    archive = [r for f in (1, 2) for r in (row(LEFT, 30, 65, f), row(RIGHT, 117, 65, f))]
    parent = row(LEFT + RIGHT, 28, 156, 3)
    sibling = row(RIGHT, 117, 65, 3, "ocr_recovery")
    pixels = np.zeros((120, 250, 3), np.uint8)
    return pixels, [parent, sibling], [(parent, (parent,))], archive


def response(text=LEFT, score=.99, points=None):
    return [[(points or [(2, 0), (67, 0), (67, 24), (2, 24)], (text, score))]]


def recover(ocr, args, *, frame=3, shot=0):
    image, rows, proposals, history = args
    return o._recover_independent_composite(ocr=ocr, frame=image, detections=rows, proposals=proposals,
                                           history=history, frame_index=frame, shot_index=shot)


class NativeCompositeRecoveryTests(unittest.TestCase):
    def test_one_call_preserves_raw_parent_and_emits_exact_model_observation(self):
        args = fixture()
        model = Mock()
        model.ocr.return_value = response()
        raw, sibling = args[1]
        recovered = recover(model, args)
        model.ocr.assert_called_once()
        self.assertEqual(recovered, replace(row(LEFT, 30, 65, 3, "ocr_recovery"), confidence=.99))
        self.assertIs(args[1][0], recovered)
        self.assertIs(args[1][1], sibling)
        self.assertIs(args[2][0][0], raw)
        self.assertIs(args[2][-1][0], recovered)
        self.assertIs(args[2][-1][1][0], recovered)


if __name__ == "__main__":
    unittest.main()
