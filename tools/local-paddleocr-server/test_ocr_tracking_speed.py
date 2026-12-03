import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import profile_ocr_kf8 as profile
import video_ocr_timeline_v4_smooth_fix3_no_flicker as ocr


class TrackingSpeedTests(unittest.TestCase):
    def run_track(self, observations, *, optimized=True, smooth=True):
        frames = [np.full((100, 400, 3), index, np.uint8) for index in range(12)]
        cap = Mock()
        cap.read.side_effect = [(True, frame) for frame in frames]
        bbox = observations[0].bbox
        segment = ocr.SegmentDraft('test', 'caption', 0, 0, 11, bbox, bbox, 10, len(observations))
        calls = []

        def match(**kwargs):
            frame = int(kwargs['frame'][0, 0, 0])
            calls.append((frame, kwargs['predicted']))
            return ocr.PixelBBox(20 + frame * 3, 25, 40, 20), (0.1 if frame == 6 else 0.96)

        with patch.object(ocr, 'match_template_bbox', side_effect=match):
            result = ocr.track_segment_observations(
                cap, segment=segment, observations=observations,
                metadata=ocr.VideoMetadata('test.mp4', 400, 100, 30, 12, 0.4),
                match_threshold=0.6, smooth_profile=smooth, skip_redundant_matches=optimized,
            )
        self.assertEqual(cap.read.call_count, 12)
        return result, calls

    def observations(self):
        return [ocr.BBoxObservation(i, ocr.PixelBBox(20 + 3 * i, 25, 40, 20), 0.98)
                for i in range(12)]

    def test_direct_reads_skip_all_matches_but_keep_observations(self):
        old, old_calls = self.run_track(self.observations(), optimized=False)
        new, new_calls = self.run_track(self.observations())
        self.assertEqual(old, new)
        self.assertEqual(len(old_calls), 11)
        self.assertEqual(new_calls, [])

    def test_mixed_sources_dropout_jump_and_velocity_are_unchanged(self):
        items = self.observations()
        items[2] = ocr.BBoxObservation(2, items[2].bbox, 0.7)
        items[4] = ocr.BBoxObservation(4, items[4].bbox, 0.95, 'reuse')
        items[5] = ocr.BBoxObservation(5, items[5].bbox, 0.7, 'fragment_projection')
        items[7] = ocr.BBoxObservation(7, ocr.PixelBBox(290, 25, 40, 20), 0.98)
        items[8] = ocr.BBoxObservation(8, ocr.PixelBBox(240, 25, 40, 20), 0.98, 'ocr_recovery')
        items = [item for item in items if item.frame not in {3, 6, 9}]
        old, old_calls = self.run_track(items, optimized=False)
        new, new_calls = self.run_track(items)
        self.assertEqual(old, new)
        self.assertLess(len(new_calls), len(old_calls))
        self.assertTrue({2, 3, 4, 6, 7, 9}.issubset({frame for frame, _ in new_calls}))
        # Predicted bboxes also depend on the velocity carried from skipped matches.
        self.assertTrue(all(call in old_calls for call in new_calls))

    def test_sensitive_profile_keeps_legacy_matches(self):
        old, old_calls = self.run_track(self.observations(), optimized=False, smooth=False)
        new, new_calls = self.run_track(self.observations(), smooth=False)
        self.assertEqual((old, old_calls), (new, new_calls))
        self.assertEqual(len(new_calls), 11)

    def test_direct_predicate_boundaries_and_template_independence(self):
        previous = ocr.PixelBBox(10, 25, 40, 20)
        meta = ocr.VideoMetadata('test.mp4', 400, 100, 30, 12, 0.4)
        for source, confidence, x, expected in [
            ('ocr', 0.90, 36, True), ('ocr', 0.89, 36, False),
            ('ocr', 0.99, 37, False), ('ocr_recovery', 0.90, 250, True),
            ('fragment_projection', 0.5, 49, True), ('fragment_projection', 0.5, 50, False),
            ('reuse', 0.99, 10, False),
        ]:
            raw = ocr.BBoxObservation(1, ocr.PixelBBox(x, 25, 40, 20), confidence, source)
            with self.subTest(source=source, confidence=confidence, x=x):
                self.assertEqual(ocr.prefer_raw_observation(raw, previous, np.zeros(2)), expected)
                if expected:
                    for score in (0, 0.6, 1):
                        result = ocr.select_tracked_observation(
                            frame_index=1, raw=raw, matched_bbox=ocr.PixelBBox(330, 65, 40, 20),
                            match_score=score, previous_bbox=previous, velocity=np.zeros(2),
                            metadata=meta, match_threshold=0.6,
                        )
                        self.assertIs(result, raw)


class BaselineProfileTests(unittest.TestCase):
    def test_baseline_requires_same_video_range_and_settings(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = argparse.Namespace(video=Path('test.mp4').resolve(), start_time=0.0,
                                      duration=60.0, full_video=False)
            report = {'exit_code': 0, 'arguments': [str(args.video), '--output', 'old.json',
                      '--tracking-mode', 'keyframes', '--motion-profile', 'smooth',
                      '--sample-step-frames', '1', '--ocr-scale', '1.0',
                      '--frame-read-mode', 'sequential', '--start-time', '0.0', '--end-time', '60.0']}
            (root / 'sequential.profile.json').write_text(json.dumps(report), encoding='utf-8')
            (root / 'sequential.timeline.json').write_text('{"segments": []}', encoding='utf-8')
            self.assertEqual(profile.load_baseline(root, args), (report, {'segments': []}))
            # Parent CLI defaults are ints; worker reports contain parsed floats.
            args.start_time = 0
            args.duration = 60
            self.assertEqual(profile.load_baseline(root, args), (report, {'segments': []}))
            args.duration = 30
            with self.assertRaisesRegex(ValueError, 'do not match'):
                profile.load_baseline(root, args)

    def test_cli_defaults_accept_worker_baseline_without_running_ocr(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            video = root / 'video.mp4'
            video.touch()
            report = {'exit_code': 0, 'arguments': [str(video.resolve()), '--output', 'old.json',
                      '--tracking-mode', 'keyframes', '--motion-profile', 'smooth',
                      '--sample-step-frames', '1', '--ocr-scale', '1.0',
                      '--frame-read-mode', 'sequential', '--start-time', '0.0', '--end-time', '60.0']}
            (root / 'sequential.profile.json').write_text(json.dumps(report), encoding='utf-8')
            (root / 'sequential.timeline.json').write_text('{"segments": []}', encoding='utf-8')
            argv = ['profile_ocr_kf8.py', str(video), '--mode', 'sequential',
                    '--baseline-dir', str(root), '--output-dir', str(root / 'new')]
            # Stop at the worker boundary; this verifies the real argparse path.
            with patch.object(profile.sys, 'argv', argv), \
                    patch.object(profile.subprocess, 'call', return_value=130) as run:
                self.assertEqual(profile.main(), 130)
            run.assert_called_once()


if __name__ == '__main__':
    unittest.main()
