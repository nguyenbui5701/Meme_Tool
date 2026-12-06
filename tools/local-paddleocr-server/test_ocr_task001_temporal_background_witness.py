"""Temporal lookalikes are not independent evidence of a clean background."""

import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from test_ocr_task001_native_composite_recovery import fixture, recover, response


class TemporalBackgroundWitnessTests(unittest.TestCase):
    def test_perfect_match_cannot_release_a_persistent_third_glyph(self):
        args = fixture()
        pixels = args[0]
        cv2.putText(pixels, "H", (101, 55), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2, cv2.LINE_AA)
        references = [pixels.copy(), pixels.copy()]
        self.assertTrue(all(np.array_equal(reference, pixels) for reference in references))
        before = args[1][:], args[2][:]
        model = Mock()
        model.ocr.return_value = response()
        self.assertIsNone(recover(model, args))
        model.ocr.assert_called_once()
        self.assertEqual((args[1], args[2]), before)

    def test_perfect_scene_shift_also_preserves_a_scene_locked_third_glyph(self):
        # An exact alignment, even with independently aligned context,
        # contains the same glyph when the overlay moves with the scene.
        args = fixture()
        current = args[0]
        cv2.putText(current, "H", (101, 55), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2, cv2.LINE_AA)
        current[16:22, 50:130] = 130
        previous = np.roll(current, shift=(2, -3), axis=(0, 1))
        aligned = np.roll(previous, shift=(-2, 3), axis=(0, 1))
        self.assertTrue(np.array_equal(current, aligned))
        model = Mock()
        model.ocr.return_value = response()
        self.assertIsNone(recover(model, args))
        model.ocr.assert_called_once()


if __name__ == "__main__":
    unittest.main()
