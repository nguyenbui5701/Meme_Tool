import inspect
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


class Capture:
    def __init__(self, frames):
        self.frames = frames
        self.position = 0
        self.seeks = []
        self.released = False

    def set(self, prop, index):
        assert prop == ocr.cv2.CAP_PROP_POS_FRAMES
        self.position = int(index)
        self.seeks.append(self.position)
        return True

    def read(self):
        if self.position >= len(self.frames):
            return False, None
        frame = self.frames[self.position]
        self.position += 1
        return True, frame.copy()

    def release(self):
        self.released = True


class FrameReaderTests(unittest.TestCase):
    def collect(self, mode, start=0, step=1, available=40):
        # Two shots with otherwise identical pixels exercise OCR reuse as well.
        frames = [np.full((54, 96, 3), 70 if i < 20 else 170, np.uint8) for i in range(available)]
        capture = Capture(frames)
        with patch('sys.argv', ['ocr', 'mock.mp4', '--output', 'unused.json',
                                '--tracking-mode', 'keyframes', '--sample-step-frames', str(step)]):
            settings = ocr.parse_args()
        kwargs = {name: getattr(settings, name) for name in inspect.signature(ocr.collect_video_detections).parameters
                  if hasattr(settings, name)}
        kwargs.update(video_path=Path('mock.mp4'), metadata=ocr.VideoMetadata('mock.mp4', 96, 54, 30, 40, 40 / 30),
                      ocr=Mock(), start_frame=start, end_frame=40, edge_change_veto=True, frame_read_mode=mode)
        calls = []

        def recognize(**parameters):
            index = parameters['frame_index']
            self.assertTrue(np.array_equal(parameters['frame'], frames[index]))
            calls.append(index)
            return [ocr.Detection('\u540c\u4e00\u53e5\u8bdd', ocr.PixelBBox(20, 20, 50, 15), .99,
                                  index, parameters['shot_index'])]

        with patch.object(ocr.cv2, 'VideoCapture', return_value=capture), \
                patch.object(ocr, 'run_ocr_on_frame', side_effect=recognize):
            result = ocr.collect_video_detections(**kwargs)
        self.assertTrue(capture.released)
        return result, calls, capture.seeks

    def test_dense_read_preserves_ocr_reuse_and_cuts(self):
        old, new = self.collect('seek'), self.collect('sequential')
        self.assertEqual(old[:2], new[:2])
        self.assertEqual(len(old[2]), 40)
        self.assertEqual(new[2], [0])
        self.assertEqual(new[0][1], [20])

    def test_nonzero_start_has_no_offset(self):
        old, new = self.collect('seek', start=7), self.collect('sequential', start=7)
        self.assertEqual(old[:2], new[:2])
        self.assertEqual(new[2], [7])
        self.assertEqual(new[0][0][0].frame, 7)

    def test_sparse_sampling_keeps_legacy_seek_behavior(self):
        for step in (2, 3):
            with self.subTest(step=step):
                self.assertEqual(self.collect('seek', start=5, step=step),
                                 self.collect('sequential', start=5, step=step))

    def test_decode_failure_does_not_repeat_the_previous_frame(self):
        old, new = self.collect('seek', available=12), self.collect('sequential', available=12)
        self.assertEqual(old[:2], new[:2])
        self.assertEqual([d.frame for d in new[0][0]], list(range(12)))


if __name__ == '__main__':
    unittest.main()
